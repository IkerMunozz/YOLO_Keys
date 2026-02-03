from pathlib import Path

folders = [
    r"C:\Users\Iker\Desktop\Yolo\yolo\dataset\train\labels",
    r"C:\Users\Iker\Desktop\Yolo\yolo\dataset\valid\labels",
    r"C:\Users\Iker\Desktop\Yolo\yolo\dataset\test\labels",
]

for folder in folders:
    folder_path = Path(folder)
    print(f"\nRevisando carpeta: {folder_path}")

    if not folder_path.exists():
        print(f"❌ NO EXISTE: {folder_path}")
        continue

    for txt in folder_path.glob("*.txt"):
        print(f"  Procesando: {txt.name}")
        lines = txt.read_text().splitlines()
        new_lines = []

        for line in lines:
            line = line.lstrip()  # quita espacios al inicio
            if line.startswith("0 "):
                print("    → Cambiando 0 por 80")
                line = "80 " + line[2:]
            new_lines.append(line)

        txt.write_text("\n".join(new_lines))

print("\n✅ Proceso terminado")


