"""LoRA adaptorunu kurma: sifirdan ya da onceki bir versiyondan.

SFT -> DPO, LLM hattinin standart adimidir. Platformda iki sablon da
vardi ama birlestirilemiyordu: egitim yalnizca katalogdaki bir taban
modelden baslayabiliyordu.

Iki yol KARISTIRILMAMALIDIR:

  - `resume_from_checkpoint`: AYNI sablon, egitim DURUMU (optimizer,
    scheduler, adim sayaci) geri yuklenir, kosu kaldigi yerden surer.
  - `init_from_weights`: YALNIZCA agirliklar alinir, optimizer sifirdan
    kurulur, adim 0'dan baslar, sablon farkli olabilir.

Bu modul ikincisini uygular ve uc sablonun tamami buradan gecer. Ayni
sozlesmeyi uc yerde tutmak, bu projede defalarca ayrisma uretti.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from common.reporter import OUTPUT_DIR, Reporter, download_prefix

# peft'in gomme katmani adlari (peft.utils.constants.EMBEDDING_LAYER_NAMES).
EMBEDDING_LAYER_NAMES = ("embed_tokens", "lm_head")


def embedding_save_choice(model: Any, built_vocab: int | None) -> bool | str:
    """`save_pretrained(save_embedding_layers=...)` icin AGSIZ karar.

    peft'in varsayilani `"auto"`, gommeler hedeflenmemisse sozlugun
    buyutulup buyutulmedigini anlamak icin HER kayitta taban modelin
    `config.json`unu Hub'da arar (HEAD istegi). Canli (hukuk SFT): istek
    iki kayitta koptu ve yeniden denendi; internetsiz bir kurulumda her
    kayit yeniden denemelerle yavaslar. Ayni karar yerelde verilir: sozluk
    adaptor kurulduktan sonra buyuduyse gommeler kaydedilir; gommeler
    hedeflenmisse (`"auto"`nun ilk dali) yine kaydedilir; aksi halde hayir.
    Platform sozlugu hic buyutmez; kontrol ileride buyutulurse diye vardir.
    """
    current = getattr(getattr(model, "config", None), "vocab_size", None)
    if built_vocab is not None and current is not None and current != built_vocab:
        return True
    targets = [
        getattr(config, "target_modules", None)
        for config in (getattr(model, "peft_config", None) or {}).values()
    ]
    if any(isinstance(target, str) for target in targets):
        # Desen (or. regex): peft kendisi eslestirir. Platform liste kullanir.
        return "auto"
    return any(name in (target or ()) for target in targets for name in EMBEDDING_LAYER_NAMES)


def pin_embedding_save(model: Any) -> Any:
    """`model.save_pretrained`i agsiz gomme karariyla sarar (Trainer da bunu cagirir)."""
    built_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
    save = model.save_pretrained

    def save_pretrained(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("save_embedding_layers", embedding_save_choice(model, built_vocab))
        return save(*args, **kwargs)

    model.save_pretrained = save_pretrained
    return model


def find_adapter_dir(root: Path) -> Path | None:
    """`adapter_config.json` iceren dizin. Bulunamazsa None."""
    config = next(root.rglob("adapter_config.json"), None)
    return config.parent if config else None


def build_peft_model(
    model: Any,
    spec: dict[str, Any],
    reporter: Reporter,
    *,
    lora_config: Any,
    get_peft_model: Any,
) -> Any:
    """Adaptoru kurar: istenmisse ONCEKI agirliklardan, yoksa sifirdan.

    Onceki agirliklar ISTENIP indirilemezse **hata firlatir**. Sessizce
    sifirdan baslamak, kullanicinin zincirledigini sandigi bir egitimi
    bastan kosturmak olurdu - B1'in aynisi: dogru gorunen bir sayi,
    yanlis bir seyi olcer.
    """
    prefix = spec.get("init_from_weights")
    if not prefix:
        return pin_embedding_save(get_peft_model(model, lora_config))

    from peft import PeftModel

    local = OUTPUT_DIR / "init-weights"
    downloaded = download_prefix(str(prefix), local)
    if not downloaded:
        raise RuntimeError(
            f"Baslangic agirliklari indirilemedi: {prefix}. Egitim "
            "durduruldu - istenen agirliklar yerine sifirdan baslamak, "
            "kullanicinin zincirledigini sandigi egitimi bastan kosturmak "
            "olurdu."
        )

    adapter_dir = find_adapter_dir(local)
    if adapter_dir is None:
        raise RuntimeError(
            f"Indirilen {downloaded} dosya icinde `adapter_config.json` yok: "
            f"{prefix}. Bu checkpoint bir LoRA adaptoru tasimiyor."
        )

    # `is_trainable=True` olmadan adaptor DONDURULMUS yuklenir ve egitim
    # hicbir sey ogrenmez: loss duser gibi gorunur, agirliklar degismez.
    model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    reporter.log(
        f"Onceki versiyonun adaptorunden baslaniyor: {adapter_dir.name} "
        f"({downloaded} dosya, {trainable:,} egitilebilir parametre). "
        "Optimizer sifirdan kurulur; bu bir DEVAM degil, yeni bir egitimdir."
    )
    return pin_embedding_save(model)
