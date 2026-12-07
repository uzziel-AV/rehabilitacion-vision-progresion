"""
Saca de un zip de esqueletos de NTU (por ejemplo nturgbd_skeletons_s001_to_s017.zip)
solo los archivos .skeleton cuyo nombre empieza con los prefijos que indiques,
sin descomprimir todo el zip.

Uso:
  python extraer_esqueletos.py --zip "C:\\Users\\alvar\\Downloads\\nturgbd_skeletons_s001_to_s017.zip" --prefijos S001 --salida esqueletos_s001
"""
import argparse
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True, help="ruta del zip de esqueletos")
    ap.add_argument("--prefijos", nargs="+", default=["S001"],
                    help="prefijos de nombre a extraer, ej. S001 S018")
    ap.add_argument("--salida", default="esqueletos_s001")
    args = ap.parse_args()

    out = Path(args.salida)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(args.zip) as z:
        for info in z.infolist():
            nombre = Path(info.filename).name
            if info.is_dir() or not nombre.endswith(".skeleton"):
                continue
            if not any(nombre.startswith(p) for p in args.prefijos):
                continue
            with z.open(info) as src, open(out / nombre, "wb") as dst:
                dst.write(src.read())
            n += 1
    print(f"Listo: {n} archivos .skeleton en {out}")


if __name__ == "__main__":
    main()
