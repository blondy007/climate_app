# Diseño de ClimateApp

Referencias visuales consultadas el 20 de octubre de 2026:

- [Apple Weather](https://apps.apple.com/us/app/weather/id1069513131/): temperatura
  protagonista, previsión horaria horizontal y días con rangos de temperatura.
- [CARROT Weather](https://www.meetcarrot.com/weather/): ilustración meteorológica,
  lectura rápida y datos agrupados en módulos.
- [Windy](https://www.windy.com/): selección de fuentes y comparación de modelos,
  con detalle disponible sin saturar la consulta principal.

La implementación conserva Streamlit y los servicios existentes. Usa una paleta
costera de azul petróleo, fondos claros u oscuros y acentos cálidos, tipografía del sistema,
secciones abiertas y SVG originales locales. No añade bibliotecas, cuotas,
recursos remotos de diseño ni suscripciones.

## Navegación

- Tiempo: lugar, próxima hora, franja horaria, cuatro indicadores y días con rangos.
- Aciertos: evaluación observada por variable y antelación; estado vacío explicativo
  mientras se acumulan observaciones, sin mostrar métricas ficticias.
- Histórico: análisis original, con filtros, estaciones, umbrales y carga de CSV
  accesibles desde un panel plegable en la propia página, también en móvil.
- Ajustes: apariencia, modelo principal, gestión de lugares, cuenta personal, fuentes y licencias.

El selector Automático / Claro / Oscuro recuerda la elección por navegador.
El modo automático sigue el dispositivo; secciones, formularios, navegación y
gráficos comparten la paleta. La gestión muestra cada lugar con su botón Quitar,
y un apartado de lugares quitados permite recuperarlo conservando su archivo.
El aviso de retirada ofrece Deshacer. Los alias distinguen sitios con nombres
iguales; mientras no tengan alias, el selector añade coordenadas para diferenciarlos.
La cabecera ofrece lugares en una franja horizontal desplazable, sin desplegable,
con selección por toque y teclado. Ubicación actual solicita el permiso nativo;
los errores ofrecen reintentar o elegir un lugar guardado. El botón de gestión
desplaza directamente a Tus lugares. El modelo principal se elige mediante una
lista de opciones en Ajustes y se recuerda por navegador; la portada identifica
siempre la fuente efectiva y avisa si debe utilizar otra disponible.
Los indicadores se centran, con cuatro columnas en escritorio y dos en móvil.
Los contenedores internos limitan su ancho al disponible, también después de
cambiar la orientación o pasar de escritorio a móvil. Los indicadores nativos
invisibles de los botones quedan anclados a su propia opción, dentro del scroll
de lugares. La página no se desplaza lateralmente; las franjas de lugares y horas
conservan su desplazamiento independiente. Los scripts invisibles siguen montados
fuera del flujo y el CSS no reserva una fila vacía encima de la marca.

Las filas diarias son botones accesibles con teclado y área táctil completa.
El contenedor Markdown de cada fila elimina el margen negativo de Streamlit
para que contenido, botón y fondo tengan la misma altura. El resaltado seleccionado
usa un fondo tenue y una marca lateral. El foco de teclado se dibuja hacia dentro
y no invade los días contiguos.
Al elegir una se resaltan y se abre su franja horaria, con vuelta a las próximas
24 horas. Solo aparecen las horas disponibles del día y horizonte elegidos.
Los cambios de lugar o modelo reinician la selección; un horizonte que ya no
incluye el día también la reinicia. Los días de 25 horas conservan ambas horas
repetidas con su zona, y la portada sigue describiendo la próxima hora prevista.

Los iconos por hora muestran sol y nubes entre el 15 % y menos del 85 % de
nubosidad. El icono diario resume las horas diurnas disponibles: solo muestra
un cielo despejado o nuboso si más de tres cuartas partes de las horas con
datos coinciden. En los demás casos muestra nubes y claros. Si solo hay horas
nocturnas, las usa con icono nocturno.

Una hora muestra lluvia desde 0,1 mm y un 50 % de probabilidad cuando la fuente
aporta ese porcentaje. Con solo el dato en mm, se usa el umbral de cantidad.
El día lleva el icono de lluvia si se cumple ese criterio en al menos la mitad
de las horas de su resumen. Cuando la lluvia se concentra en algunas horas,
una gota acompaña al icono del cielo. El porcentaje de la fila diaria es el
máximo horario disponible. Si el icono indica lluvia de horas sin probabilidad
y el máximo conocido es inferior al 50 %, la fila muestra los mm acumulados.

La previsión muestra temperatura y sensación térmica juntas en portada, horas y
rangos diarios; Evolución muestra ambas curvas. Comparar modelos y Climatología
permiten elegir la sensación, que también figura en tablas, CSV y Aciertos.
Se calcula por hora con temperatura, humedad y viento de la misma fuente (o las
variables del consenso), usando [Steadman a la sombra](https://www.bom.gov.au/info/thermal_stress/#atapproximation).
El viento a 10 m se convierte de km/h a m/s; no se añade radiación solar. Se
requieren los tres datos finitos, humedad de 0 a 100 %, viento no negativo y
temperatura meteorológica plausible (-100 a 70 °C). No se rellena con temperatura
cuando falta un dato. Los rangos diarios parten de las sensaciones horarias y
las tablas indican su cobertura. La banda P10–P90 sigue siendo solo de temperatura.
Climatología y Aciertos aplican el mismo método a las observaciones completas;
la sensación no se presenta como una medición directa. Se deriva al consultar,
sin migraciones ni cambios de datos archivados, cuotas o consultas externas.
El análisis histórico original conserva sus índices de frío/calor existentes.

La tabla estática de indicadores del histórico aplica la paleta activa también
a sus celdas y cabeceras. No usa el filtro del canvas de los archivos grandes:
texto, fondo y separadores siguen los modos claro, oscuro y automático. Si no
cabe en móvil, se desplaza dentro de su propio contenedor.

Streamlit se actualiza de 1.37.0 a 1.38.0 para corregir el fallo de su árbol de
bloques que podía dejar la pantalla en blanco al cambiar la vista
([corrección oficial](https://github.com/streamlit/streamlit/pull/9276)).

La previsión usa un lienzo continuo: horas y días no tienen marco, y viento,
humedad y lluvia se leen como una lista de datos con separadores finos. Los
gráficos, indicadores del histórico y conclusiones también prescinden de cajas
decorativas. La tarjeta principal conserva la ilustración y el color del cielo;
los campos de formulario mantienen su contorno para reconocerlos como controles.
La primera hora no lleva un resaltado que pueda confundirse con una selección.

En móvil la navegación queda al alcance del pulgar en una barra inferior continua,
con icono y texto activos en color, sin tarjetas dentro de una tarjeta. Los
controles conservan interacción de teclado y foco visible. Las horas se presentan
en la zona del lugar. Los textos del usuario se escapan antes de generar HTML.

Dentro de Tiempo se mantienen las vistas Evolución, Comparar modelos y Climatología,
la selección de fuentes y horizontes, las tablas completas y las descargas previas.
Los datos ausentes aparecen como una raya; los iconos se derivan de las variables
disponibles y no crean probabilidades ni observaciones. La temperatura protagonista
siempre se identifica como previsión de la próxima hora disponible.

WeatherNext y el consenso privado conservan el control de acceso existente. La
gestión pública de estaciones y umbrales mantiene la autorización del propietario.

Rediseño de portada · 21/10/2026: referencias de jerarquía de
[Apple Weather](https://support.apple.com/en-euro/guide/iphone/iph1ac0b35f/26/ios/26) y
composición de [widgets de Pixel Weather](https://9to5google.com/2025/08/22/pixel-weather-native-widgets/).
La cabecera reúne lugar, nota de ubicación temporal y un control circular de
actualización de 44 × 44 px solo para la ubicación del dispositivo. Es un botón
nativo con nombre accesible, foco visible y el mismo callback de localización.
Los estados sin ubicación o sin previsión conservan el botón de reintento.
Temperatura y sensación ocupan la columna izquierda; ilustración y estado del
cielo, la derecha. Una franja inferior reparte los rangos de temperatura y
sensación de las próximas 24 h en dos columnas, sin cajas adicionales.
Se conservan fuente, identificación de próxima hora, P10–P90 cuando existe,
hora de actualización, aviso de datos antiguos y nota de estimación a la sombra.
El fondo mantiene contraste en ambos modos; la ilustración sigue siendo SVG local.

Ajustes en escritorio usa dos columnas independientes: apariencia, cuenta y lugares
a la izquierda; previsión y fuentes a la derecha. Cada sección empieza al terminar
la anterior de su lado, sin reservar el alto de la columna opuesta. Por debajo de
901 px se apilan en el mismo orden del documento: apariencia, cuenta, lugares,
previsión y fuentes. Las secciones mantienen su altura natural al abrir formularios y
el salto a Tus lugares apunta a su cabecera visible.
El modelo principal ocupa una cuadrícula de opciones de ancho uniforme; las filas
de lugares tienen un solo separador y botones de ancho acotado. Sus reglas CSS
se limitan a contenedores con marcadores propios para no añadir bordes o relleno
a columnas y ancestros. Los contadores de texto quedan bajo el campo, sin tapar
el icono de contraseña, y los controles numéricos comparten un único contorno.

El navegador recuerda el identificador del lugar guardado seleccionado, junto con
el modelo y la preferencia de ubicación automática. Al reabrir se valida que el
lugar siga activo antes de seleccionarlo. Las coordenadas no se guardan en el
almacenamiento del navegador. La ubicación automática muestra el nombre obtenido
por geocodificación inversa en la pestaña y en el widget; si falla, conserva la
previsión con la etiqueta genérica.

En Lugares quitados se puede recuperar o borrar definitivamente un lugar. El
borrado muestra nombre y coordenadas para distinguir duplicados y requiere sesión
personal y una segunda confirmación. Elimina el archivo del lugar elegido; quitar
un lugar continúa siendo reversible. Cada fila reúne nombre, coordenadas y controles
de 44 × 44 px: lápiz para el alias y aspa para quitar. El lápiz abre solo un editor
en línea, con campo, marca de guardar y aspa de cancelar; vacío recupera el nombre
original. Quitar exige «Sí, quitar» y conserva Deshacer. En lugares quitados, una
flecha recupera y el aspa inicia el borrado definitivo con su autorización existente.
Los iconos son SVG locales sobre botones nativos con etiqueta accesible y foco visible.
Antes de Añadir lugar solo se dibuja el separador del último lugar, sin duplicarlo
con el borde superior del desplegable.

Los lugares guardados tienen un icono circular «Actualizar previsión» dentro de la
cabecera del widget. Consulta las fuentes abiertas de ese lugar y vuelve a calcular
el consenso público, con aviso de resultado y conservación de datos ante fallos.
El control se desactiva durante quince minutos compartidos por ubicación y su ayuda
indica cuándo se puede repetir. También está disponible cuando aún no hay previsión.
Ubicación actual conserva su control específico para volver a localizar el dispositivo.
