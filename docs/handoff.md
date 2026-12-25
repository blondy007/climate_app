# Continuidad · 25 de diciembre de 2026

## Estado útil

- BLO-247 integra [Fast y Full](checks.md) sobre la base validada de BLO-297
  en c2b1c72. Los locks incluyen Streamlit 1.54.0. Registrar el resultado
  de la CI de rama en Linear por separado de la validación de la base.

- BLO-297 sobre `ea4a53e` (Streamlit 1.54). En Tiempo, la columna de ajustes
  ensanchaba el área desplazable de 390 a 692 px. CSS adaptado a `stMain` y
  `stColumn`, con máscaras centradas sin depender del ancho de las etiquetas.
  Prueba local con datos sintéticos en `scripts/check_browser_layout.cjs`:
  cuatro vistas a 320, 360, 390, 430 y 1366 px, sin desbordamiento de página.
  Tiempo publicado en `844b8e2`. La revisión física detectó en Ajustes filas
  apiladas y contraste insuficiente. Se ajustan las filas a `stLayoutWrapper`
  y los desplegables a la paleta activa. `scripts/check_settings_layout.cjs`
  cubre los cinco anchos con datos sintéticos, claro, oscuro y automático.
  Pendiente nueva aceptación de Ajustes en Brave para Android físico.

- Iconos de cielo: `35470e2` desplegado el 16/11/2026 por petición de Iván.
  Sol y nubes cubre 15–<85 % de nubosidad y el SVG deja más sol visible. Las filas
  diarias resumen las horas diurnas disponibles en lugar de usar la hora central.
  Actions 43936571421 y Coolify w7aosqceboqo7htlb3m4955u correctos. Imagen exacta
  healthy, HTTPS/health 200, Kuma Up, volumen y montaje de solo lectura correctos.
  Comprobados los iconos con datos sintéticos y visualmente en la web pública.
  Registro canónico publicado en oracle-vps-infra como `d4525e3`.
- WeatherNext: acceso aprobado y comprobado con ADC del propietario. Proyecto
  dedicado `climateapp-weathernext`, dataset `weathernext_3`, región US y billing
  deshabilitado. Cloud Billing API y Earth Engine API habilitadas, sin vincular
  facturación. Ambas tablas reales tienen el esquema requerido, pero son vistas:
  dry run actual 6.54 TB y una sola inicialización 2.67 TB (límite existente 2 GiB).
  No se ejecutó ninguna consulta meteorológica BigQuery. GCS statistics accesible
  sin Requester Pays, pero cada chunk contiene un mapa mundial por variable/hora;
  no se descargaron chunks meteorológicos ni se implementó ese adaptador.
  El propietario completó el registro Earth Engine no comercial/Comunidad;
  API confirma REGISTERED_NOT_COMMERCIALLY. Adaptador puntual implementado:
  WEATHERNEXT_BACKEND=earthengine, exige billing false + registro no comercial,
  cuota compartida 240 lecturas/día, conserva init/celdas por hora y malla. Assets
  indexan system:time_start por init, por eso se usa end_time como hora válida.
  Primera lectura real aislada de Los Narejos: 351 horas hasta 12/11 12:00 UTC,
  inits 28/10 12/14 UTC; 90 pruebas Python + 16 Node pasan.
  Despliegue e09d65fa47b6842ce7eeec53ce6cd7ec84ac0065 autorizado específicamente
  por Iván tras rechazo inicial del push. Actions 40773994045 success y Coolify
  wg8bgcolkk17izrmlccr71ni finished. Imagen exacta running/healthy comprobada el
  29/10; HTTPS/health 200, sesión anónima no-store, Kuma 5 Up y logs 10m sin errores.
  Recopilación real persistida y consenso privado disponibles para Los Narejos,
  Torrejón de Ardoz y Costa Adeje: 348 horas WeatherNext futuras hasta 12/11 12:00 UTC
  en la comprobación y 359 de consenso. Tres tareas WeatherNext ok, collector idle.
  Archivo privado bajo
  `/data/coolify/applications/xk53thwe7wzp3wah1qxvttvg/secrets/google-adc.json`, root
  0600/directorio 0700; copia/restauración aislada idéntica y carpeta ya cubierta por
  backup integral. Montaje con destino /run/secrets/google-adc.json:ro y tres
  variables solo runtime aplicados. Verificado Docker RW=false para ADC, RW=true
  para el volumen original /app/data y binding 127.0.0.1:8501 conservados. Aislamiento
  público/personal y login verificados en las 90 pruebas; sesión anónima real correcta.
  No se ejecutaron nuevas consultas para la UI ni se leyó/exportó SQLite para
  pruebas de interfaz; la verificación backend emitió solo estados/recuentos.
  Cierre canónico publicado en oracle-vps-infra master como 88c7e74.
  Sin tareas funcionales pendientes; no repetir el despliegue ni las consultas.
  No publicar más código sin nueva petición. Detalles en docs/weathernext-setup.md.
- Interfaz anterior: `08edaac75c1e9fa7c43dff1a126ebe60b11c1049`, desplegada por petición
  de Iván desde `codex/settings-section-order`. Apariencia → Tu cuenta → Tus lugares
  a la izquierda; previsión/fuentes a la derecha; orden móvil igual y un separador
  antes de Añadir lugar. Actions 39657325068: 84 Python + 16 Node y disparador API
  correctos. Verificado el 26/10: imagen exacta running/healthy, HTTPS/health 200,
  logs acotados sin errores, Kuma 5 Up, volumen y binding conservados. Aceptación
  pública: orden correcto, borde superior de Añadir lugar 0 px y sin desbordamiento.
  Evidencia: test-results/settings-section-order-production.png. Rollback: b4a8fda.
  Cierre del despliegue y aprobación WeatherNext publicados en oracle-vps-infra
  master como `1f9d95d`. No hay tareas pendientes del despliegue de Ajustes.
- Controles de lugares: `11cf633a1a3c8bf9f38c232ca1da32e3789874a5`, publicada por petición
  de Iván desde `codex/compact-place-controls`. Actions 39653861713: 84 Python + 16 Node
  correctas y disparador API correcto. Imagen exacta running/healthy, HTTPS/health 200,
  logs de arranque limpios, Kuma 5 Up, volumen y binding local conservados. Tus lugares
  usa lápiz y aspa por fila, alias en línea con guardar/cancelar y confirmación antes
  de quitar. Lugares quitados usa recuperar/aspa; borrado definitivo mantiene sesión
  personal y confirmación. 9 pruebas enfocadas correctas (alias, cancelación, duplicados,
  selección, recuperación y autorización). Capturas locales con datos ficticios en
  `test-results/compact-place-controls-mobile.png` y `compact-place-confirmation-mobile.png`.
  Editor comprobado en producción a 390 px sin guardar cambios ni quitar lugares.
  Evidencia: `test-results/compact-place-controls-production.png`. Registro canónico
  publicado como `8ea732d` en master de oracle-vps-infra (apps/climate-app.md e
  inventory/applications.yaml). Sin tareas pendientes de este despliegue.
- Referencia del arreglo de actualización: `083c25c6dba25827baccdf5a6a10a0f437bc4ad0`.
  Rama anterior `codex/manual-weather-refresh`. Despliegue y registro documental
  aprobados expresamente por Iván. Actions 39647808142: 83 Python + 16 Node correctas
  y disparador API correcto. Despliegue completamente automático, sin fallback.
- Actualizar previsión es un icono circular dentro del widget de lugares guardados.
  Consulta las cuatro fuentes abiertas, conserva cuota gratuita, respeta Expires de
  MET Norway y recalcula el consenso público con el método existente. Límite por lugar
  compartido de quince minutos en SQLite; fallos conservan los datos anteriores.
  Funciona también sin previsión previa. WeatherNext y lluvia experimental intactos.
- Pruebas aisladas: cuota, caché, concurrencia, duplicados, fallos parciales/totales,
  selector sin None al cambiar opciones y recuperación del componente montado tarde.
  Clic local a 390 px cambió datos ficticios de 18 a 21 °C. Prueba real de Los Narejos
  autorizada aparte tras rechazo de auto-review: éxito a las 19:57 CEST, hora actualizada
  e icono desactivado. Captura pública: `test-results/manual-refresh-production.png`.
- Imagen exacta running/healthy, HTTPS/health 200, sesión anónima no-store, logs limpios,
  binding 127.0.0.1:8501 y volumen original conservados. Kuma 5 Funcional desde 19:56
  tras el reemplazo (404 breve a las 19:55). No se leyó/exportó SQLite ni credenciales
  de producción para verificar la interfaz; solo se ejecutó la actualización aprobada.
- Coolify 403 resuelto: su lista solo admitía Tailscale, pero Nginx ve la pasarela
  Docker 10.0.2.1. Excepción /32 autorizada, persistida y verificada por SSH; API admite
  la pasarela y rechaza una IP externa. Actions real confirma el arreglo. Se mantienen
  token, panel privado y puertos. Rollback: retirar únicamente 10.0.2.1/32 de la lista.
- Selección recordada por navegador, nombre aproximado de ubicación automática y
  borrado definitivo de lugares quitados ya publicados. El borrado exige sesión personal
  y segunda confirmación; elimina solo el ID elegido. No se borraron lugares reales.
  Los rediseños de portada, histórico y Ajustes están resueltos: no reabrirlos.
- Registros de infraestructura `2a442d3` y cierre `01ad94c` publicados en master de
  oracle-vps-infra: versión activa, modo automático y aceptación real documentados.
  Sin tareas pendientes de esta corrección ni otro despliegue de aplicación.

## Preferencias y límites

- Respuestas breves y verificaciones proporcionadas. No repetir comprobaciones sin motivo.
- No desplegar ni hacer push a oracle-production sin petición explícita nueva. Los commits
  locales de continuidad no deben provocar otro despliegue.
- App pública desde móvil sin Tailscale; administración privada con Tailscale. Coste 0 EUR.
- Login personal persistente implementado; WeatherNext aprobado, pendiente integración viable.
- Después de cerrar este trabajo, Iván prevé separar front y back para web de escritorio
  y móvil, Android muy probable e iPhone posible. No se ha iniciado la migración.

## Consultar solo si aplica

- Interfaz y actualización: climate_app/ui/forecast_dashboard.py, design.py, weather.css;
  climate_app/forecast/refresh.py; criterios en docs/design.md y docs/operations.md.
- Operación: skill oracle-vps-ops y repo local Oracle_cloud/oracle-vps-infra.
- Radar separado: research/nowcast/README.md e informe results/2026-10-20.md. Captura
  congelada como máximo hasta 27/10/2026 20:00:15 UTC; no ampliar ni publicar.
  Heartbeat validar-lluvia-de-climateapp en el chat anterior: no duplicarlo.
- Adjuntos sin versionar conservados. test-results es local e ignorado; no cargar su
  cronología completa. Las capturas y fixtures no contienen credenciales reales.

Este resumen es el punto de partida del chat nuevo; no es una orden de iniciar trabajos.
