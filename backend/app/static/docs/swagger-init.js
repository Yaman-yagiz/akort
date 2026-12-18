// Swagger UI startup script. It is a separate file: the page carries no inline
// script and follows the app's CSP (script-src 'self'). The online validator
// (validator.swagger.io) is off: the docs make no requests off the machine.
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
