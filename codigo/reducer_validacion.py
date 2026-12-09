import sys

resultados = {}

for linea in sys.stdin:
    dataset, indicador, valor = linea.strip().split("\t")
    valor = float(valor)
    clave = (dataset, indicador)

    if clave not in resultados:
        resultados[clave] = valor
    elif indicador == "minimo":
        resultados[clave] = min(resultados[clave], valor)
    elif indicador == "maximo":
        resultados[clave] = max(resultados[clave], valor)
    else:
        resultados[clave] += valor

for (dataset, indicador), valor in sorted(resultados.items()):
    print(f"{dataset}\t{indicador}\t{valor:g}")
