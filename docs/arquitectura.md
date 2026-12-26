# Arquitectura

El paquete `churn` hace una sola cosa: convertir una tabla de clientes en una lista de llamadas que compensa hacer. Las dependencias van en un sentido: la demo y la terminal usan el paquete; el paquete no sabe que existen.

```mermaid
flowchart LR
  subgraph Construir["churn reproduce"]
    datos[data/train.csv] --> dataset --> validation
    candidates --> validation
    estimators --> candidates
    validation --> evaluation --> report
    report --> informe[docs/evaluacion.md]
    estimators --> json[models/scorecard.json]
  end
  subgraph Usar["churn plan · churn explain · churn demo"]
    json --> scorecard
    scorecard --> campaign --> lista[Lista de llamadas]
    scorecard --> explain --> motivos[Motivos de cada cliente]
  end
```

| Módulo | Qué decide |
|---|---|
| `schema.py` | Qué columnas y rangos se aceptan. Junta todos los problemas antes de quejarse |
| `reading.py` | Leer el CSV de otra persona: con comas o como lo guarda una hoja de cálculo en español |
| `dataset.py` | Dónde están los datos y si son, byte a byte, los de las cifras publicadas |
| `binning.py`, `bins.py` | Aprender en qué grupos se parte cada variable, y saber a cuál va cada valor |
| `estimators.py` | Cómo se entrena la tabla de puntos, y la regla manual contra la que compite |
| `scorecard.py` | El modelo servido: sumar pesos. Se guarda en JSON |
| `candidates.py` | Qué modelos se comparan y qué ajustes puede probar cada uno |
| `validation.py` | Validación cruzada anidada |
| `metrics.py`, `segments.py` | Cifras con su intervalo, calibración y fallos por grupo |
| `evaluation.py` | La comparación y la elección del modelo |
| `campaign.py` | Desde qué riesgo compensa llamar y cuánto se espera ganar |
| `explain.py`, `wording.py` | Los motivos de cada cliente, en castellano |
| `report.py`, `charts.py` | Escribir el informe |
| `cli.py`, `reproduce.py`, `app/` | Las entradas: terminal y demo |

## Decisiones

**Una tabla de puntos en vez de un bosque.** Cada variable se corta en unos pocos grupos y cada grupo suma o resta. Queda a milésimas de XGBoost, cabe en un JSON que se lee a simple vista y explica cada caso sin aproximaciones: los motivos *son* la cuenta. Además, abrir un JSON no ejecuta código, y abrir un `.joblib` sí.

**Los cortes se aprenden dentro de cada partición.** Elegir «menos de 5 horas» mirando todos los clientes sería enseñarle al modelo el examen. Por eso los cortes son parte del estimador y no un preprocesado aparte.

**Se ajusta por pérdida logarítmica y no por AUC.** El AUC solo mira el orden. Para saber si una llamada compensa, el 30 % tiene que ser un 30 %.

**Una categoría que el modelo no conoce cuenta como el cliente medio** y se dice en los motivos. Codificada sin más, se confundiría en silencio con otra categoría.

**La tasa de abandono real es una entrada.** En los datos se va la mitad de la gente. Sin corregirlo, el modelo exagera el riesgo en cualquier negocio normal; el efecto en dinero está medido en [la evaluación](evaluacion.md).
