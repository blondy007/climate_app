# Checks de ClimateApp

Los checks de [BLO-247](https://linear.app/blondy007/issue/BLO-247/extender-el-estandar-a-watchit-y-climate-app) usan CPython 3.11.18 y, para Full, Node.js 24.22.3. Las versiones están en `.python-version` y `.node-version`. El contenedor de producción continúa en la serie `python:3.11-slim`.

## Preparar el entorno

Crea la `.venv` de este checkout con CPython 3.11.18. Elige el lock de tu plataforma. Si ya hay una `.venv` de otra versión, usa un checkout nuevo o conserva el entorno previo antes de crear el nuevo.

### Windows x64

El binario usado fue [CPython 3.11.18 x64 de Astral, edición install_only](https://github.com/astral-sh/python-build-standalone/releases/tag/20261208). Su archivo tiene SHA-256 `9a4d936b6e4a476bb389c05dc4b09bdc5af438dc9324fc0f780a8060d1449141`. Puedes extraerlo en `.python.local`, antes de crear la .venv.

```powershell
& ./.python.local/python/python.exe -m venv .venv
& ./.venv/Scripts/python.exe -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-checks-win-x64.lock
```

### Linux x64

El comando `python3.11` debe apuntar a CPython 3.11.18.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip --isolated install --index-url https://pypi.org/simple --require-hashes --only-binary=:all: -r requirements-checks-linux-x64.lock
```

Los locks derivan de `requirements.txt` y fijan las dependencias transitivas. Para regenerarlos, usa uv 0.13.14 y revisa el resultado antes de reinstalar.

```sh
uv pip compile --python-version 3.11.18 --python-platform x86_64-pc-windows-msvc --generate-hashes --only-binary=:all: -o requirements-checks-win-x64.lock requirements.txt
uv pip compile --python-version 3.11.18 --python-platform x86_64-unknown-linux-gnu --generate-hashes --only-binary=:all: -o requirements-checks-linux-x64.lock requirements.txt
```

## Elegir una ejecución desde la raíz

### Windows

```powershell
& ./.venv/Scripts/python.exe -I scripts/check.py --mode Fast
& ./.venv/Scripts/python.exe -I scripts/check.py --mode Full
```

### Linux y CI

El workflow [Validate ClimateApp](../.github/workflows/validate.yml) usa este comando.

```sh
.venv/bin/python -I scripts/check.py --mode Full
```

- **Fast** comprueba Python y la `.venv`, ejecuta `git diff --check` y `pip check`, y pasa la suite de previsión por defecto. Usa `--pattern test_automatic_location.py` para elegir otro módulo.
- **Full** comprueba además la versión de Node, compila la aplicación y ejecuta la suite completa Python y las pruebas Node. Un fallo de pruebas o de un comando se refleja en el código de salida.

Los tests Python se ejecutan en una copia temporal que excluye datos locales, con SQLite ficticio y sin la configuración de ClimateApp y Google del entorno. Las conexiones Python se limitan a loopback para las pruebas HTTP de sesión. Los fixtures Node se ejecutan desde el checkout, con módulos incorporados y red simulada en memoria. Así Node puede resolver los archivos en Windows cuando el sandbox impide acceder a los antecesores del temporal de Python.

El workflow de validación usa Ubuntu 24.04, el lock Linux y el mismo ejecutor local. Su permiso es de lectura y el checkout descarta las credenciales de Git. La instalación puede acceder a PyPI. Fast y Full no instalan paquetes ni consultan a proveedores meteorológicos.

Elige Fast para cambios acotados o Full para integración. Full incluye la suite de Fast en el descubrimiento general. Ambos comprueban las 61 versiones instaladas del lock y su correspondencia con los pines directos. No encadenes los dos modos en el mismo SHA y entorno. En Windows y Linux el éxito devuelve 0 y se elimina la copia temporal al terminar.

En ramas internas main y codex/** se valida el push. Para otros orígenes, incluidos forks, se valida la petición de cambios hacia main u oracle-production. Oracle Deploy conserva sus comprobaciones independientes. Las pruebas visuales con fixtures se seleccionan según la interfaz afectada y la aceptación física se registra aparte.
