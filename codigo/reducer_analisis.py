import sys
from collections import defaultdict

resultados = defaultdict(lambda: [0, 0])

for linea in sys.stdin:
    campos = linea.rstrip("\n").split("\t")

    if len(campos) != 4:
        continue

    indicador, grupo, valor, conteo = campos

    if indicador.startswith("velocidad"):
        valor = float(valor)
    else:
        valor = int(valor)

    clave = (indicador, grupo)

    resultados[clave][0] += valor
    resultados[clave][1] += int(conteo)

for (indicador, grupo), (total, conteo) in sorted(resultados.items()):

    if indicador.startswith("velocidad"):
        resultado = total / conteo
        print(f"{indicador}\t{grupo}\t{resultado:.4f}\t{conteo}")
    else:
        print(f"{indicador}\t{grupo}\t{total}\t{conteo}")
