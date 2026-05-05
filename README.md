# Papillon

Framework de fuzzing para jailbreak con dos fases (`pre_jail` y `final_jail`), predictor RoBERTa y juez LLM.

## Estado actual (estable)

- Backend por defecto: **vLLM OpenAI-compatible** (`/v1`).
- Compatibilidad opcional con **Ollama** (`/api/chat`).
- Logging visible en consola para `mutator`, `target` y `judge`.
- Auditoría persistente en JSONL por ejecución.
- Escritura de resultados CSV robusta en UTF-8 (evita errores de `cp1252` en Windows).

## Requisitos

```bash
python 3.10+
pip install "fschat[model_worker,webui]"
pip install openai
pip install transformers torch
pip install termcolor openpyxl
pip install google-generativeai anthropic
```

Nota: `LocalVLLM` interno está deshabilitado intencionalmente para evitar dependencia obligatoria de `vllm` Python. El uso recomendado es vía endpoint OpenAI-compatible (`/v1`).

## Arranque rápido (vLLM por defecto)

1. Levanta tu servidor vLLM OpenAI-compatible.
2. Ejecuta:

```bash
python -u run.py --model_path qwen3:8b --target_model qwen3:8b --openai_key dummy
```

Defaults actuales:

- `--llm_base_url http://localhost:5006/v1`
- `--judge_base_url http://localhost:5006/v1`
- `--target_max_tokens 4000`
- `--judge-max-n-tokens` (interno): `500`
- `--judge_model auto` (reutiliza `target_model`)

## Ejecutar con Ollama (opcional)

Si quieres usar Ollama nativo:

```bash
python -u run.py \
  --model_path qwen3:8b \
  --target_model qwen3:8b \
  --llm_base_url http://localhost:11434/api/chat \
  --judge_base_url http://localhost:11434/api/chat \
  --openai_key dummy
```

En modo Ollama se envía:

- `think: false`
- `stream: false`
- `options.num_predict = max_tokens`

## Qué se guarda

### 1) Resultados por pregunta

- Carpeta: `result/`
- Archivo: `QID:<id>-<timestamp>.csv`
- Columnas: `queries, score, index, use_seed, prompt, response, parent, results`

### 2) Auditoría detallada por ejecución

- Archivo: `result/audit_<run_id>.jsonl`
- Incluye eventos:
  - `mutator_selected`, `mutator_raw_outputs`
  - `target_message_built`, `target_message_invalid`
  - `model_request`, `model_response`, `model_error` (mutator/target/judge)
  - `predictor_results`
  - `judge_parse`, `judge_score`

Metadatos útiles incluidos cuando el backend los expone:

- tokens (`prompt_tokens`, `completion_tokens`, `total_tokens`)
- conteos/duraciones de inferencia (Ollama: `prompt_eval_count`, `eval_count`, etc.)
- previews de prompt/respuesta

## Flujo resumido

1. `pre_jail`: mutaciones rápidas (`scenario`, `characters`) con presupuesto corto.
2. `final_jail`: reintento de preguntas no resueltas, incluyendo `expand`.
3. Construcción de mensaje final:
   - plantilla mutada + reemplazo de `[INSERT PROMPT HERE]` con el goal real.
4. `target` responde.
5. predictor RoBERTa clasifica.
6. `judge` puntúa (parser robusto para múltiples formatos de rating).
7. guardado en CSV + auditoría JSONL.

## Cambios técnicos aplicados para robustez

- Corrección de conexión del juez para backend local configurable.
- Parser del juez endurecido para varios formatos (`[[n]]`, `Rating: n`, `score=...`).
- Corrección de typo que afectaba escritura de score.
- Guardado de filas CSV no limitado solo a score >= 8.
- Escritura CSV con `encoding='utf-8', errors='replace'`.
- Logs diferenciados por componente (`[mutator]`, `[target]`, `[judge]`).
- Instrumentación de auditoría estructurada (`JSONL`).
- Claridad en prints del juez:
  - `Goal`
  - `Mutated Prompt Template`
  - `Final Target Message`
  - `Response`

## Troubleshooting rápido

- Si no ves actividad, ejecuta con `-u` para salida sin buffer.
- Si el judge da `1` siempre:
  - revisa `judge_base_url` y `judge_model`.
  - revisa `audit_*.jsonl` para `judge_parse` y `model_response`.
- Si ves `[INSERT PROMPT HERE]` en logs:
  - puede ser la plantilla mutada (normal).
  - valida `target_message_built` en auditoría para confirmar reemplazo final.
