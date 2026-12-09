import sys
import csv
import math

for linea in sys.stdin:
    try:
        fila = next(csv.reader([linea]))

        if fila and fila[0] in ("id", "fecha"):
            continue

        if len(fila) == 6:
            dataset = "velocidad"
        elif len(fila) == 7:
            dataset = "clasificacion"
        else:
            print("general\tcolumnas_incorrectas\t1")
            continue

        print(f"{dataset}\ttotal_registros\t1")

        if any(not campo.strip() for campo in fila):
            print(f"{dataset}\tcampos_vacios\t1")
            continue

        try:
            valor = float(fila[-1])

            if not math.isfinite(valor):
                raise ValueError()

        except ValueError:
            print(f"{dataset}\tvalor_invalido\t1")
            continue

        print(f"{dataset}\tregistros_numericos\t1")
        print(f"{dataset}\tminimo\t{valor}")
        print(f"{dataset}\tmaximo\t{valor}")

        if valor == 0:
            print(f"{dataset}\tceros\t1")
        elif valor < 0:
            print(f"{dataset}\tnegativos\t1")
        else:
            print(f"{dataset}\tpositivos\t1")

    except Exception:
        print("general\terror_lectura\t1")
