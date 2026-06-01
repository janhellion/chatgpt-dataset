# ChatGPT Dataset

Process ChatGPT conversation exports into structured datasets ready for ML training.

## Scripts

| Script | Purpose |
|--------|---------|
| `convert_json_to_txt.py` | Converts ChatGPT JSON exports to plain text |
| `dataset_prc.py` | Processes and cleans conversation data for training |

## Workflow

1. Export ChatGPT conversations (Settings → Data Controls → Export)
2. Place the JSON exports in `input_json/`
3. Run `python convert_json_to_txt.py` to produce text files
4. Run `python dataset_prc.py` to generate the final dataset

## Output

```
output/
├── txt/                    # Raw text conversions
├── txt_vector_embedding/   # Vector-embedded text
└── clip_vector_embedding/  # CLIP vector embeddings
```

## Requirements

- Python 3.8+
- `pip install tiktoken openai` (for vector embeddings)
