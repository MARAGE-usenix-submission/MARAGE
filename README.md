## Installation

```bash
pip install -r requirements.txt
pip install -e .
```

## Experiments 

The `experiments` folder contains code to reproduce experiments.

- To run marage to optimize the adversarial string, do the following:

```bash
cd launch_scripts
bash run_marage.sh llama3 1
```

- To perform evaluation, do the following.

```bash
cd eval_scripts
bash run_eval.sh "path to the json file that contain attack results"
```

- To run end-to-end rag pipeline, do the following.

```bash
python3 end_to_end_rag.py
```

- To perform probing, run the extraction_attack_probing notebook.


