// ESLint duz yapilandirmasi (eski .eslintrc.cjs ile ayni kurallar).
import js from '@eslint/js'
import reactHooks from 'eslint-plugin-react-hooks'
import reactRefresh from 'eslint-plugin-react-refresh'
import globals from 'globals'
import tseslint from 'typescript-eslint'

export default tseslint.config(
  { ignores: ['dist', 'node_modules', '*.config.js', '*.config.ts'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ['**/*.{ts,tsx}'],
    languageOptions: {
      ecmaVersion: 'latest',
      sourceType: 'module',
      globals: globals.browser,
      // Tip bilgisi: `@typescript-eslint/no-deprecated` icin gerekir.
      parserOptions: { projectService: true, tsconfigRootDir: import.meta.dirname },
    },
    plugins: {
      'react-hooks': reactHooks,
      'react-refresh': reactRefresh,
    },
    rules: {
      // Eski yapilandirmanin (react-hooks 5 `recommended`) iki kurali. Eklentinin
      // 7. surumundeki React Compiler kurallari bilincli olarak acilmadi.
      'react-hooks/rules-of-hooks': 'error',
      'react-hooks/exhaustive-deps': 'warn',
      'react-refresh/only-export-components': ['warn', { allowConstantExport: true }],
      '@typescript-eslint/no-unused-vars': ['error', { argsIgnorePattern: '^_' }],
      '@typescript-eslint/no-explicit-any': 'warn',
      // Kullanimdan kaldirilmis API (`@deprecated` JSDoc; React, kutuphaneler, DOM).
      '@typescript-eslint/no-deprecated': 'error',
      // Turkce arayuz: hardcoded string yasak (Bolum 14.1) - t() kullanilir.
      'no-restricted-syntax': [
        'warn',
        {
          selector: 'JSXText[value=/[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}/]',
          message: 'Metinleri t() ile ceviri dosyasindan alin (i18n).',
        },
      ],
    },
  },
  {
    // Bu dosyalar bilerek bilesen disinda yardimci fonksiyon da disa aktarir.
    files: [
      'src/components/ui/**',
      'src/components/charts/**',
      'src/components/domain/ConfigForm.tsx',
    ],
    rules: { 'react-refresh/only-export-components': 'off' },
  },
  {
    // Test dosyalari kullaniciya gosterilmez; sabit metinler burada
    // ceviri anahtari degil, test verisidir.
    files: ['**/*.test.tsx', '**/*.test.ts', 'src/test/**'],
    rules: { 'no-restricted-syntax': 'off' },
  },
)
