import sys
import csv

for linea in sys.stdin:
    fila = next(csv.reader([linea.rstrip("\r\n\t")]))

    if len(fila) == 8:
        vialidad = fila[2]
        velocidad = float(fila[5])
        hora = fila[6]
        dia = fila[7]

        print(f"velocidad_vialidad\t{vialidad}\t{velocidad}\t1")
        print(f"velocidad_hora\t{hora}\t{velocidad}\t1")
        print(f"velocidad_dia\t{dia}\t{velocidad}\t1")

    elif len(fila) == 9:
        vialidad = fila[2]
        categoria = fila[5]
        cantidad = int(fila[6])
        hora = fila[7]

        print(f"vehiculos_categoria\t{categoria}\t{cantidad}\t1")
        print(f"vehiculos_vialidad\t{vialidad}\t{cantidad}\t1")
        print(f"vehiculos_hora\t{hora}\t{cantidad}\t1")
