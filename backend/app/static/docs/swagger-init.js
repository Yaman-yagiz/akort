// Swagger UI baslatma betigi. Ayri dosyadir: sayfa satir ici betik tasimaz ve
// uygulamanin CSP'sine (script-src 'self') uyar. Cevrimici dogrulayici
// (validator.swagger.io) kapali: belge makineden disari istek atmaz.
window.ui = SwaggerUIBundle({
  url: '/api/openapi.json',
  dom_id: '#swagger-ui',
  layout: 'BaseLayout',
  deepLinking: true,
  showExtensions: true,
  showCommonExtensions: true,
  validatorUrl: null,
  presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
})
