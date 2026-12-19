# Arquitectura para producción

## Contexto y supuestos

El servicio es **CPU-bound** (álgebra lineal densa y un solver), **sin estado** y lo consumirán tanto equipos internos como clientes. Las cargas pequeñas (decenas de activos) resuelven en milisegundos; universos grandes pueden tardar segundos. Diseño pensando en eso: un camino síncrono simple y uno asíncrono para lo pesado.

## Componentes

1. **API (FastAPI en contenedor).** El mismo servicio de la pregunta 1, empaquetado con Docker, detrás de un balanceador. Despliegue en **AWS ECS Fargate** (o Cloud Run): escala horizontalmente sin administrar nodos.
2. **Entrada y seguridad.** API Gateway/ALB con **WAF**, TLS, autenticación (JWT de la app de Fintual para uso interno, API keys con *rate limiting* por cliente para externos), límites de tamaño y validación estricta de input (ya implementada en el servicio).
3. **Modo asíncrono para cargas grandes.** `POST /jobs` guarda el CSV en **S3** (cifrado, con TTL), encola un mensaje en **SQS** y responde `202` con un `job_id`; workers del mismo contenedor consumen la cola y escriben el resultado en S3/DynamoDB; el cliente consulta `GET /jobs/{id}` o recibe un webhook. Los workers escalan por **largo de cola**, no por CPU.
4. **Caché.** Clave = hash(archivo + parámetros). El mismo universo con los mismos parámetros se resuelve una sola vez (Redis o S3). El cálculo es determinista, así que es seguro.
5. **Fuente de datos.** En producción los retornos no deberían subirse a mano: el servicio leería precios desde el almacén de datos de mercado de Fintual (PostgreSQL/Snowflake) y calcularía los retornos. El upload de CSV queda como interfaz para pruebas y clientes externos.
6. **Frontend (si aplica).** Un componente React dentro de la app existente que llama a la API (subir/seleccionar universo, mover `risk_level`/`max_weight`, ver la frontera eficiente). Si el consumidor principal es otro servicio (Rails/Django), basta la API.
7. **Infraestructura como código y CI/CD.** **Terraform** para toda la infraestructura. **GitHub Actions**: lint, tests (`pytest`), build de imagen, push a ECR, despliegue a *staging* con pruebas de humo y promoción a producción con *rolling/blue-green* y rollback automático si falla el health check.
8. **Observabilidad.** Logs estructurados (JSON) con `request_id`, métricas (latencia p50/p95/p99, tasa de 422 por infactibilidad, fallos del solver, tamaño de universo, profundidad de cola), trazas con OpenTelemetry y alertas sobre SLOs (por ejemplo, 99.5% de disponibilidad y p95 < 2 s en modo síncrono). Dashboard en Grafana/CloudWatch.

## Decisiones y por qué

- **Contenedor gestionado (Fargate/Cloud Run) en vez de Kubernetes.** Una sola aplicación sin estado no justifica operar un clúster. Kubernetes tendría sentido si Fintual ya lo opera y esto es un servicio más.
- **Cola + workers en vez de solo escalar la API.** Un request largo bloquea CPU y arriesga timeouts del balanceador. Separarlos da latencia predecible en el camino síncrono y backpressure en el pesado.
- **Stateless + caché por hash.** Escalar horizontalmente es trivial, y los reintentos y los picos no recalculan.
- **Mínimo dato persistido.** Los retornos pueden ser sensibles: cifrado en reposo, TTL corto y sin guardar archivos del cliente más allá del job.
- **Despliegues graduales con rollback.** El riesgo de un optimizador no son las caídas sino los resultados incorrectos: además de los tests unitarios, el pipeline compara en *staging* los resultados contra un conjunto de casos de referencia antes de promover.

## Evolución

Validación *walk-forward* y control de *turnover*, solver cónico dedicado (Clarabel/OSQP) para universos grandes, y versionado del modelo (`/v1`) para poder cambiar el método de estimación sin romper a los clientes.
