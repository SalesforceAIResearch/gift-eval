# GIFT-EVAL: A Benchmark for General Time Series Forecasting Model Evaluation

[![arXiv](https://img.shields.io/badge/GiftEval-2402.02592-b31b1b.svg)](https://arxiv.org/abs/2410.10393)
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-TrainTestDataset-FFD21E)](https://huggingface.co/datasets/Salesforce/GiftEval) 
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-PretrainDataset-FFD21E)](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain)
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-LeaderBoard-FFD21E)](https://huggingface.co/spaces/Salesforce/GIFT-Eval)

![gift eval main figure](artefacts/gifteval.png)

| Benchmark             | Freq. Range        | Num. of Domain | Pretraining data | Num. of var. | Pred. Len. | Benchmark Methods | Prob. Forecasting |
|-----------------------|--------------------|----------------|------------------|--------------|------------|-------------------|-------------------|
| Monash (Godahewa et al., 2021) | Secondly ~ Yearly | 7              | No               | Uni          | Short      | Stat./DL          | No                |
| TFB (Qiu et al., 2024)         | Minutely ~ Yearly | 6              | No               | Uni/Multi    | Short      | Stat./DL          | No                |
| LTSF (Zeng et al., 2022)       | Minutely ~ Weekly | 5              | No               | Multi        | Long       | Stat./DL          | No                |
| BasicTS+ (Shao et al., 2023)   | Minutely ~ Daily  | 3              | No               | Multi        | Short/Long | Stat./DL          | No                |
| GIFT-Eval (our work)           | Secondly ~ Yearly | 7              | Yes              | Uni/Multi    | Short/Long | Stat./DL/FM       | Yes               |

GIFT-Eval is a comprehensive benchmark designed to evaluate general time series forecasting models across diverse datasets, promoting the advancement of zero-shot forecasting capabilities in foundation models.

To facilitate the effective pretraining and evaluation of foundation models, we also provide a non-leaking pretraining dataset --> [GiftEvalPretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain).

## Announcements

- Check out [GIFT-Eval-CTX](https://huggingface.co/spaces/Salesforce/GIFT-Eval-CTX), our new benchmark for contextual forecasting, which evaluates whether models can turn verified forward-looking information—such as planned events, external conditions, and expert expectations—into more accurate numerical forecasts.

## Update Log

### 2026-12-28

- Models with exactly equal MASE or CRPS on a task now share the average of the positions they occupy. Previously, alphabetical order broke ties.
- Across all 211 submissions at the time of the correction, 5 models changed position in the overall MASE ranking and 6 in the overall CRPS ranking. The largest move was two places. The top 10 for each metric and all submitted scores remained unchanged.
- Submissions now require both MASE and CRPS for every dataset configuration. The leaderboard no longer fills missing ranking metrics with a column average. See [issue #305](https://github.com/SalesforceAIResearch/gift-eval/issues/305).

### 2026-12-25

- We added **API** to **Replication Code** for evaluations that use a hosted forecasting service, including ensembles that call an API for some forecasts. Access may require credentials even when the evaluation code is public.
- The leaderboard now opens with **Replication Code** set to **Yes** to give greater visibility to teams that share their models and replication code. By default, models appear in **Test leakage** groups ordered **No**, **Yes**, then **N/A**. Within each group, the lowest **MASE rank** appears first.
- All models remain on the leaderboard. Choose **Select all** under **Replication Code** to include every submission. You can adjust the filters and click any column heading to change the sort order. Your choices carry across views and leave benchmark scores and ranks unchanged.

### 2025-10-17
- Introduced **Replication Code** with the original labels **Yes** and **No** to indicate whether submitters shared their evaluation code publicly.

### 2025-08-25
- Added new model type: Zero-shot to distinguish between foundation model submissions that don't use training data of GIFT-Eval. Now models tagged with zero-shot indicate that the model is not trained on the GIFT-Eval training data. Test data leakage is still separately tracked with the TestData Leakage column. For a model be tagged as `zero-shot`, it must both not have test data leakage and not use any training split from GIFT-Eval. (You can check the [discussion](https://github.com/SalesforceAIResearch/gift-eval/discussions/47) that led to this change.)

### 2025-08-05
- Added new columns to the leaderboard: Organization, TestData Leakage, and MASE_Rank. TestData Leakage is a binary indicator specifying whether any test data was present in the training set. MASE_Rank reflects the model's ranking based on the MASE metric, aligned with the ranking scheme used for CRPS_Rank. These additions were made in response to multiple requests from independent groups seeking fairer comparisons. With these updates, the leaderboard now supports sorting by models that do not leak test data, and viewers can choose to rank models based on either MASE_Rank or CRPS_Rank, depending on their use case.

- Added new model type: Agentic to indicate submissions that use agentic system to generate the forecasts.


### 2025‑07‑24
- Corrected the Naive and Seasonal Naive scores to match the latest GIFT‑Eval notebooks. Most model rankings remain unchanged; only a few near the bottom shifted slightly (AutoETS and Timer each dropped two places now at 35th and 36th places respectively, while NBEATS moved up one now at 27th place).

## Installation
1. Clone the repository and change the working directory to `GIFT_Eval`.
2. Create a conda environment:
```
python3 -m venv myenv
source myenv/bin/activate
```

3. Install required packages:

If you just want to explore the dataset, you can install the required dependencies as follows:
```
pip install -e .
```

If you want to run baselines, you can install the required dependencies as follows:
```
pip install -e .[baseline]
```
Note: The specific instructions for installing the [Moirai](notebooks/moirai.ipynb) and [Chronos](notebooks/chronos.ipynb) models are available in their relevant notebooks.

4. Get the train/test dataset from [huggingface](https://huggingface.co/datasets/Salesforce/GiftEval).

```
hf download Salesforce/GiftEval --repo-type=dataset --local-dir PATH_TO_SAVE
```

5. Set up the environment variables and add the path to the data:
```
echo "GIFT_EVAL=PATH_TO_SAVE" >> .env
```

## Getting Started

### Iterating the dataset

We provide a simple class, `Dataset` to load each dataset in our benchmark following the gluonts interface. It is highly recommended to use this class to split the data to train/val/test for compatibility with the evaluation framework and other baselines in the leaderboard. You don't have to stick to gluonts interface though as you can easily implement a wrapper class to load the data iterator in a different format than gluonts.

This class provides the following properties:

- `training_dataset`: The training dataset.
- `validation_dataset`: The validation dataset.
- `test_data`: The test dataset.

Please refer to the [dataset.ipynb](notebooks/dataset.ipynb) for an example of how to iterate the train/val/test splits of the dataset.
### Running baselines

We provide examples of how to run the statistical, deep learning, and foundation baselines in the [naive.ipynb](notebooks/naive.ipynb), [feedforward.ipynb](notebooks/feedforward.ipynb) and [moirai.ipynb](notebooks/moirai.ipynb) and [chronos.ipynb](notebooks/chronos.ipynb) notebooks. Each of these notebooks wrap models available in different libraries to help you get started. You can either follow these examples or implement your own wrapper class to iterate over the splits of the dataset as explained in the [dataset.ipynb](notebooks/dataset.ipynb) notebook.

Each of these notebooks will generate a csv file called `all_results.csv` under the `results/<MODEL_NAME>` folder containing the results for your model on the gift-eval benchmark. Regardless of the model you choose and how you run it, you can submit your results to the leaderboard by following the instructions in the [Submitting your results](#submitting-your-results) section.

### Sample output file
A sample output file is located at `results/Naive/all_results.csv`.

The file contains the following columns:

- `dataset`: The name of the dataset configuration, e.g. `electricity/15T/short`.
- `model`: The name of the model, e.g. `naive`.
- A column for each evaluation metric used, e.g. `eval_metrics/MSE[mean]`, `eval_metrics/MSE[0.5]`, etc.
- `domain`: The domain of the dataset, e.g. `Web/CloudOps`.
- `num_variates`: The number of variates in the dataset, e.g. `1`.

The first column in the csv file is the dataset config name which is a combination of the prettified dataset name, frequency and the term (The sample notebooks, e.g. [naive.ipynb](notebooks/naive.ipynb), show how to get this name, please follow the same format to align with the leaderboard.):
```python
f"{dataset_name}/{freq}/{term}"
```

## Submitting your results

### Evaluation 

```python
res = evaluate_model(
        predictor,
        test_data=dataset.test_data,
        metrics=metrics,
        batch_size=512 ,
        axis=None,
        mask_invalid_label=True,
        allow_nan_forecast=False,
        seasonality=season_length,
    )
```

We highly recommend you to evaluate your model using gluonts `evaluate_model` function as it is compatible with the evaluation framework and other baselines in the leaderboard. Please refer to the sample notebooks where we show its use with statistical, deep learning and foundation models for more details. However, if you decide to evaluate your model in a different way please follow the below conventions for compatibility with the rest of the baselines in our leaderboard. Specifically:

1. Aggregate results over all dimensions (following `axis=None`)
2. Do not count `nan` values in the target towards calculation (following  `mask_invalid_label=True`).
3. Make sure the prediction does not have `nan` values (following `allow_nan_forecast=False`).
   
### Submission
Submit your results to the leaderboard by creating a pull request that adds your results to the `results/<YOUR_MODEL_NAME>` folder. Your PR should contain only a folder with two files called `all_results.csv` and `config.json`. The `config.json` file should contain the following fields:
```json
{
    "model": "YOUR_MODEL_NAME",
    "model_type": "one of statistical, deep-learning, agentic, pretrained, fine-tuned or zero-shot",
    "model_dtype": "float32, etc.",
    "model_link": "To your HF model link, e.g., https://huggingface.co/amazon/chronos-t5-small",
    "code_link": "Link to your replication code, e.g., https://github.com/SalesforceAIResearch/gift-eval/blob/main/notebooks/chronos.ipynb",
    "org": "YOUR_ORG_NAME",
    "testdata_leakage": "one of Yes or No",
    "replication_code_available": "one of Yes, API, or No"
}
```

#### Field Descriptions

- **`model`**:  
  A short identifier for your model (e.g., `my_model_v1`).

- **`model_type`**:  
  Choose one of the following:
  - `statistical`: Traditional time series models such as ARIMA, ETS, etc.  
  - `deep-learning`: Neural network models trained from scratch.  
  - `agentic`: Multi-step systems that use agents or LLMs to reason, generate or select forecasts.  
  - `pretrained`: Foundation models trained once on large-scale data and applied as-is
    to each dataset. The pretraining corpus may include GIFT-Eval train splits.
  - `zero-shot`: A specific version of pretrained models whose pretraining data has no
    common datasets with GiftEval data pool (both train and test).
  - `fine-tuned`: Models that start from a completed pretrained checkpoint and undergo a
    further training stage using GIFT-Eval train/validation data. This covers both
    per-dataset fine-tuning (a separate training job and set of weights for each of the
    97 tasks) and continual pretraining (a single additional training run whose data mix
    includes GIFT-Eval train splits, producing one checkpoint applied to all tasks).

  > **Note:** The key difference between `pretrained` and `fine-tuned` is the presence of a
  > separate training stage with GIFT-Eval train/validation data on top of an already-complete base checkpoint. A model whose
  > single pretraining run happens to include GIFT-Eval train data is `pretrained`; a model
  > that takes a finished checkpoint and trains it further on GIFT-Eval data is `fine-tuned`.

  > **Note:** For a model to be tagged as `zero-shot` it should satisfy two requirements:
  >  1.  Do not leak test data, and
  >
  >  2. Do not train on the train split of any GIFT-Eval dataset.
 
- **`model_dtype`**:  
  The floating-point precision used in inference or training (e.g., `float32`, `bfloat16`, etc.).

- **`model_link`**:  
  A public link to your model (ideally on Hugging Face or another accessible hub).

- **`code_link`**:
  Link to your public evaluation code, preferably a notebook in this repository or a standalone public repository. Include the link for API clients too, if available.

- **`org`**:  
  The organization or team submitting the model.

- **`testdata_leakage`**:
  Indicates whether the model has been trained on data that overlaps with our test datasets, or whether test set performance was used to tune, select or route models.

  > **Important:** We only consider leakage into the **test** split of the GIFT-Eval benchmark.  
  > If your training data includes any dataset that is part of our test corpus it must be labeled as `Yes`.  
  > Models trained solely on our provided [training split](https://huggingface.co/datasets/Salesforce/GiftEval) do **not** count as leaking, since our train splits are carefully constructed using earlier horizons that do not overlap with the test set.
  >
  > Using test set performance to choose hyperparameters, models or routing also counts as leakage, even if no model was trained on test data. This includes the published test scores of other submissions. Make these choices on the validation split instead.

- **`replication_code_available`**:
  Choose the label that describes how you generated the submitted forecasts.
  - `Yes` — Your evaluation code is public and can reproduce the forecasts without a hosted inference API.
  - `API` — Your evaluation used a hosted forecasting service, even if only one ensemble member called it. Use this label even when the client code is public or the service requires credentials.
  - `No` — Your evaluation code is not public and you did not use a hosted inference API.

  > **Note on reproducibility**
  >
  > The leaderboard maintainers have reproduced results for every model labeled **Yes**. They have also reproduced results for some models labeled **API** when submitters shared the required credentials. For details, search for the model name in the [GIFT-Eval pull requests on GitHub](https://github.com/SalesforceAIResearch/gift-eval/pulls?q=is%3Apr) and read the discussion on its submission.

**For API submissions**, include the following details in your pull request description.

- Name the forecasting service and model version you used. For ensembles, identify which members called the service.
- State whether the service requires credentials and explain how maintainers can request evaluation access privately.

Keep API keys and other credentials out of the pull request, notebooks, and submitted files.

The final `all_results.csv` file should contain `98` lines (`1` header and `97`
dataset configurations) and exactly `15` columns: `4` for dataset, model, domain
and num_variates and `11` for the evaluation metrics.

Every row must include finite, non-negative values for both
`eval_metrics/MASE[0.5]` (MASE) and `eval_metrics/mean_weighted_sum_quantile_loss`
(CRPS). You may leave other metric cells blank when the metric is undefined.

Before opening a pull request, validate your submission from the repository root:

```bash
python scripts/validate_results.py results/<YOUR_MODEL_NAME>
```

Maintainers can validate every committed submission with:

```bash
pytest -q tests/test_validate_results.py
```

The validator checks the required files and config fields, documented config
labels, CSV shape and columns, the complete set of dataset configurations and
their domain/num_variates metadata, present metric values, and that
`<YOUR_MODEL_NAME>` matches the model in `config.json` and every CSV row.

## Time Series Features Analysis

Add NUM_CPUS to your .env file to run the analysis in parallel.

```
echo "NUM_CPUS={N}" >> .env
```

To replicate the time series feature analysis in the paper, run the following command:

```
python -m cli.analysis datasets=all_datasets
```
This will run the analysis for all the datasets in the benchmark and generate two folders under `outputs/analysis/test`:
1. `datasets`: This folder contains the individual features for each dataset along with some some plots visualizing those features.
2. `all_datasets`: This folder contains the aggregated features for all the datasets along with some some plots visualizing those features.

Note: Expect the analysis to take long, we recommend running it on a large cpu cluster and setting the `NUM_CPUS` environment variable to the number of cores you have access to.

If you just want to try the analysis out you can run it with a few datasets by creating a new config file in the `cli/conf/analysis/datasets` folder. Follow the [`sample`](cli/conf/analysis/datasets/sample.yaml) file shared. 

```
python -m cli.analysis datasets=sample
```



## Citation
If you find this benchmark useful, please consider citing:

```
@article{aksu2024giftevalbenchmarkgeneraltime,
      title={GIFT-Eval: A Benchmark For General Time Series Forecasting Model Evaluation}, 
      author={Taha Aksu and Gerald Woo and Juncheng Liu and Xu Liu and Chenghao Liu and Silvio Savarese and Caiming Xiong and Doyen Sahoo},
      journal = {arxiv preprint arxiv:2410.10393},
      year={2024},
}
```

This repository is intended for research purposes only.
