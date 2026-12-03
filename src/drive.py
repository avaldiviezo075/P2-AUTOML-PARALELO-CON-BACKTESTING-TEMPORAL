"""Datos del curso desde la carpeta de Google Drive (compartida por enlace).

Misma logica que src/drive.py del repo de ejemplo del profesor (S14):
asegurar_mes(cfg, p) deja data/input/pN_extrac.csv listo; si ya esta, no lo vuelve a bajar.
Asi el repo puede clonarse sin datos y el pipeline los obtiene solo la primera vez.
"""
import os

_INDICE = {}


def ruta_mes(cfg, period):
    """Ruta local del archivo del mes pN (solo el extrac: el modelo no usa data_extra ni targets_extra)."""
    return os.path.join(cfg["input_dir"], f"p{int(period)}_extrac.csv")


def _indice(carpeta):
    """Nombre -> id de los archivos de la carpeta de Drive, sin descargarlos."""
    if carpeta not in _INDICE:
        import gdown
        archivos = gdown.download_folder(id=carpeta, skip_download=True, quiet=True, use_cookies=False)
        _INDICE[carpeta] = {os.path.basename(a.path): a.id for a in archivos}
    return _INDICE[carpeta]


def asegurar_mes(cfg, period):
    destino = ruta_mes(cfg, period)
    if os.path.exists(destino):
        return destino
    import gdown
    nombre = os.path.basename(destino)
    indice = _indice(cfg["drive_folder"])
    if nombre not in indice:
        raise FileNotFoundError(f"{nombre} no esta en la carpeta de Drive del curso")
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    print(f"Descargando {nombre} desde Drive")
    gdown.download(id=indice[nombre], output=destino + ".parcial", quiet=True, use_cookies=False)
    os.replace(destino + ".parcial", destino)
    return destino
