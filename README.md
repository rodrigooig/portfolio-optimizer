# Portfolio Optimizer

Servicio REST en Python (FastAPI) que, a partir de retornos diarios de un universo de activos, estima un portafolio óptimo.

- **URL del servicio:** `https://portfolio-optimizer-wine-sigma.vercel.app` (documentación interactiva en `/docs`)
- **Pregunta 2 (arquitectura de producción):** [`docs/arquitectura.md`](docs/arquitectura.md)

## Uso

```bash
python scripts/make_sample.py   # escribe examples/sample_returns.csv (data sintética, determinista)

curl -X POST https://portfolio-optimizer-wine-sigma.vercel.app/optimize-portfolio \
  -H "Content-Type: multipart/form-data" \
  -F "file=@examples/sample_returns.csv" \
  -F "risk_level=0.14" \
  -F "max_weight=0.25"
```

```json
{"optimal_portfolio": {"ASSET05": 0.25, "ASSET02": 0.2317, "ASSET01": 0.1993, "ASSET06": 0.1473, "ASSET08": 0.1134, "ASSET03": 0.0583}}
```

| Parámetro | Tipo | Significado |
|---|---|---|
| `file` | CSV | Retornos diarios. Header = tickers; una columna inicial de fechas es opcional (`date`/`fecha`, o cualquier primera columna no numérica). Acepta `,` `;` y tab. |
| `risk_level` | float > 0 | Volatilidad anualizada máxima del portafolio. `0.15` = 15%. |
| `max_weight` | float en (0, 1] | Peso máximo por activo. `0.15` = 15%. |

Query opcional `?details=true` agrega métricas (retorno y volatilidad anualizados, si el límite de riesgo quedó activo, intensidades de shrinkage). Sin ella, la respuesta es exactamente `{"optimal_portfolio": {...}}`; solo se listan los activos con peso > 0 y los pesos suman 1.

**Formato del CSV:** retornos *simples* en decimales (`0.01` = +1%), un día por fila. Las filas con algún valor faltante se eliminan; se requieren ≥ 30 filas completas y ≥ 2 activos. `scripts/make_sample.py` genera data sintética de ejemplo (8 activos, 1 año, modelo de un factor) en `examples/sample_returns.csv`.

**Errores:** `422` si el CSV o los parámetros son inválidos, o si las restricciones son imposibles de cumplir (por ejemplo `max_weight < 1/N`, o un `risk_level` bajo la volatilidad mínima alcanzable: en ese caso la respuesta incluye `min_achievable_risk`). `413` si el archivo pesa más de 4 MB.

## Método y por qué lo elegí

Resuelvo un **Markowitz con presupuesto de riesgo** (long-only):

```
maximizar    μᵀw
sujeto a     Σ wᵢ = 1,   0 ≤ wᵢ ≤ max_weight,   √(wᵀΣw) ≤ risk_level
```

**Por qué este criterio.** Los dos parámetros del endpoint son justamente un presupuesto de riesgo y un tope por activo, y este problema los usa tal cual: `risk_level` elige un punto de la frontera eficiente y `max_weight` impone diversificación. Es convexo (objetivo lineal, restricción cónica), así que el óptimo es global y el resultado es explicable: "el mayor retorno esperado que cabe en tu presupuesto de riesgo". Descarté:

- **Black-Litterman:** necesita capitalizaciones de mercado y *views* que el endpoint no recibe.
- **CVaR / Uryasev:** buen candidato si la cola importa, pero con ~2 años de retornos diarios la cola está mal estimada y el LP crece con T×N. Sería el siguiente paso.
- **Máx. Sharpe, mínima varianza, risk parity/HRP:** no usan `risk_level`, o lo usarían de forma artificial.

**Estimación robusta.** Un optimizador de media-varianza amplifica el ruido de los estimadores muestrales, así que no uso los momentos crudos:

- **Covarianza:** shrinkage de **Ledoit-Wolf (2004)** hacia `μI`. Es definida positiva incluso con más activos que observaciones. Mi implementación coincide con `sklearn.covariance.ledoit_wolf` (hay un test que lo verifica).
- **Medias:** shrinkage **Bayes-Stein (Jorion, 1986)** hacia la media del portafolio de mínima varianza. Es lo que más estabiliza el resultado, porque el retorno esperado muestral es el input más ruidoso.

**Algoritmo.**
1. Se calcula el portafolio de mínima varianza con las cotas. Si su volatilidad supera `risk_level`, el problema es infactible y se responde 422 con el mínimo alcanzable.
2. Si el portafolio de máximo retorno (solución exacta del LP: llenar los mejores activos hasta `max_weight`) ya cabe en el presupuesto, ese es el óptimo.
3. Si no, el presupuesto está activo y se resuelve con SLSQP partiendo del punto de mínima varianza (que es factible). Contrasté los resultados con `cvxpy` durante el desarrollo; difieren en ~1e-9.

Nota sobre el ejemplo del enunciado: con `risk_level=1.0` (100% de volatilidad anual) el límite de riesgo no restringe, y el resultado es el LP: los mejores activos al tope de 15%. Con valores como `0.14` el presupuesto sí limita y la solución se diversifica.

## Supuestos y límites

- Se anualiza con 252 días; retornos simples; sin costos de transacción ni restricción de *turnover*.
- Optimización *in-sample*: no hay garantía de desempeño futuro. En producción haría validación *walk-forward* y un tope de *turnover*.
- Se resuelve con SLSQP (denso, ~O(N³)): cómodo hasta unos cientos de activos. Para universos mayores usaría un solver cónico (Clarabel/OSQP).
- Límite de 4 MB por request en el despliegue en Vercel.

## Desarrollo

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest                                   # 46 tests
uvicorn main:app --reload                # http://127.0.0.1:8000/docs
docker build -t portfolio-optimizer . && docker run -p 8000:8000 portfolio-optimizer
```

Estructura: `optimizer.py` (parseo, estimadores y optimización, sin dependencias web), `main.py` (capa HTTP), `tests/`, `docs/arquitectura.md`.

## Uso de IA

Este ejercicio se desarrolló con asistencia de Claude (Anthropic) para escribir código, tests y documentación. Las decisiones de método y los supuestos están descritos arriba.
