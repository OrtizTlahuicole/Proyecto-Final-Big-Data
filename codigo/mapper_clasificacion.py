import sys
import csv
from datetime import datetime

lector = csv.reader(sys.stdin)
escritor = csv.writer(sys.stdout, lineterminator="\n")

for fila in lector:
    if not fila or fila[0] == "fecha":
        continue

    try:
        if len(fila) != 7:
            continue

        if any(not campo.strip() for campo in fila):
            continue

        fecha = datetime.strptime(
            fila[0] + " " + fila[1],
            "%Y-%m-%d %H:%M:%S"
        )

        cantidad = int(fila[6])

        if cantidad < 0:
            continue

        escritor.writerow([
            fila[0],
            fila[1],
            fila[2],
            fila[3],
            fila[4],
            fila[5],
            cantidad,
            fecha.hour,
            fecha.weekday()
        ])

    except (ValueError, IndexError):
        continue
