# Convenciones de cálculo (`algebra` y `metrics`)

## 1. Orientación de pesos y deltas
- Explica qué forma tienen los pesos de una capa lineal en PyTorch y qué representa cada eje: `(salida, entrada)` vs `(entrada, salida)`.
- Aclara cómo se define la delta efectiva ($\Delta W = W' - W$) y qué dimensiones debe tener siempre.

## 2. Precisión de referencia (`dtype`)
- Indica en qué `dtype` se calculan todas las referencias matemáticas (`float64`) y por qué no se usa `float32` ni `bfloat16` aquí.

## 3. Factor de escala ($s$)
- Explica que a este nivel la escala llega ya resuelta como un escalar numérico, sin depender de `alpha`, rangos ni formatos de archivo.

## 4. Política ante entradas con `dtype` o formas inválidas
- Documenta tu decisión: por qué las funciones exigen `float64` (en lugar de convertir en silencio) y qué excepciones lanzan (`TypeError` vs `ValueError`).

FALTA HACERLO BREVE Y EN INGLÉS