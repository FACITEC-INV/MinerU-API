# MinerU OCR Demo

This tool focuses on integrating the selected OCR model into a user-friendly Python tool, enabling seamless data extraction from Paraguayan identity documents.

## Requirements

- NVIDIA GPU with CUDA support

## Installation (Recommended with uv)

1. (Optional but recommended) Create and activate a virtual environment:

```powershell
uv venv .mineru
source .mineru/bin/activate
```

2. Install dependencies with `uv`:

```powershell
uv pip install "mineru-vl-utils[vllm]" fastapi uvicorn pillow pandas fuzzywuzzy
```

## Project Files

- `app.py`: Local script that reads `input/image.jpg`, extracts text, and parses it.
- `api.py`: FastAPI service with OCR + parsing endpoint.
- `benchmark.py`: Compatibility entry point for the unified API.
- `ci_parser.py`: Fuzzy parser that maps OCR text into structured fields.

## Quick Start (Local Script)

Run:

```powershell
python app.py
```

What it does:

- Loads the model `opendatalab/MinerU2.5-Pro-2605-1.2B`
- Reads `input/image.jpg`
- Extracts OCR blocks
- Joins text content
- Parses output into fields such as:
  - `apellidos`
  - `nombres`
  - `fecha_nacimiento`
  - `lugar_nacimiento`
  - `fecha_vencimiento`
  - `sexo`
  - `numero_documento`

## Run the OCR API

Start server:

```powershell
uvicorn api:app --host 0.0.0.0 --port 8000
```

Endpoint:

- `POST /ocr/` with an image file (`multipart/form-data`, field name: `file`)

Example request:

```powershell
curl -X POST "http://127.0.0.1:8000/ocr/" -F "file=@input/image.jpg"
```

Example response:

```json
{
  "raw_text": "APELLIDOS\nGONZALEZ\nNOMBRES\nMARIA ELENA\nFECHA DE NACIMIENTO\n12/05/1992\nLUGAR DE NACIMIENTO\nASUNCION\nSEXO\nF\nVENCIMIENTO\n12/05/2032\nDOCUMENTO 4567890",
  "json": {
    "apellidos": "GONZALEZ",
    "nombres": "MARIA ELENA",
    "fecha_nacimiento": "12/05/1992",
    "lugar_nacimiento": "ASUNCION",
    "fecha_vencimiento": "12/05/2032",
    "sexo": "F",
    "numero_documento": "4567890"
  }
}
```

## Benchmark integrado

`POST /ocr/` devuelve tambien `benchmark` con las cuatro metricas. `/benchmark/` es un alias del mismo endpoint; no requiere otro servidor. Ver [instrucciones comunes](../README.md).

## Notes

- The first model load can take time and use significant GPU memory.
- If your environment cannot use CUDA, behavior and performance may vary.

## Actualizacion del checkpoint

`api.py` y `app.py` utilizan ahora `opendatalab/MinerU2.5-Pro-2605-1.2B`, siguiendo el ejemplo oficial `vllm-engine` con `MinerUClient` y `MinerULogitsProcessor`:
https://huggingface.co/opendatalab/MinerU2.5-Pro-2605-1.2B

Este es el checkpoint actualizado de la familia MinerU2.5 compatible con la integracion elegida. La version del producto MinerU 4.x es independiente de este checkpoint; no se migra aqui a su nueva API.

Se conserva el parser y el benchmark. La compatibilidad del entorno comunicado (`mineru-vl-utils 0.2.5`, `vllm 0.11.2`) con este checkpoint debe comprobarse en el servidor; no se instalaron nuevas dependencias ni se ejecutaron inferencias en esta actualizacion.

Copiar los archivos al servidor y reiniciar la API. Guardar nuevas mediciones en una carpeta separada, por ejemplo `resultado/mineru_pro2605`. El evaluador experimental existente sigue leyendo `resultado/mineru` con la etiqueta historica MinerU2.5; adaptar su configuracion antes de evaluar las nuevas mediciones.
