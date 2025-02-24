# Data Format

Each input JSON file should be a list of annotation records. See `sample_annotation.json` for a concrete example.

## Required fields

| Field | Type | Description |
|---|---|---|
| `image_id` | string | Unique image identifier |
| `question` | string | Question posed to the VLM |
| `model_output` | string | Raw model output including CoT reasoning |
| `ground_truth` | string | Expected answer |
| `detected_objects` | list[str] | Object labels from any off-the-shelf detector (e.g. DETIC, OWL-ViT) |

## Optional fields

| Field | Type | Description |
|---|---|---|
| `image_regions` | list[dict] | Region-level annotations: `{"label": str, "bbox": [x, y, w, h]}` |
| `model_name` | string | Which VLM produced the output |
| `split` | string | Dataset split (train/val/test) |

## Notes

- `detected_objects` and `image_regions` represent what is actually visible in the image. They are used as the reference for grounding checks.
- The framework does not load images directly — it operates on saved model outputs and pre-extracted object annotations.
- You can obtain `detected_objects` by running any object detector (e.g., DETIC, Grounding DINO) on your image set and saving results to JSON.
