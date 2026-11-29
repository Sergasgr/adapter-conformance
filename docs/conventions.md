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

En lugar de exponer funciones sueltas con distintos argumentos para cada método, cada adaptador se representa como un objeto inmutable que cumple un contrato común (FactorizedDelta mediante Protocol): expone su forma (d_out, d_in) sin materializar matrices y un método dense(base_weight=None) para calcular $\Delta W$ en float64. La escala $s$ se valida y guarda dentro del objeto al instanciarlo. Para soportar métodos multiplicativos como DoRA sin afectar a los aditivos (LoRA, LoHa, LoKr), base_weight se pasa como argumento opcional en dense() en lugar de exigirse en el constructor.

split.py -> En arquitecturas reales (Llama, Qwen, Mistral), varias proyecciones lineales suelen venir fusionadas en una sola matriz de pesos dentro del checkpoint: por ejemplo, qkv_proj concatena Query, Key y Value por filas (axis=0), o gate_up_proj concatena Gate y Up por filas (axis=0). Al revés, capas como o_proj o down_proj pueden particionarse por columnas (axis=1). Para comparar un adaptador fusionado frente a adaptadores separados en la Fase 2, necesitamos dividir cualquier FactorizedDelta en sub-deltas más pequeñas que sigan cumpliendo el mismo contrato FactorizedDelta.

FALTA HACERLO BREVE Y EN INGLÉS