# House prices in King County, WA

Does a neural network predict house prices better than simpler models? The data is 21,597 house sales
in and around Seattle from May 2014 to May 2015, with 19 features such as living area, condition and
location.

![Average miss per house for each model](figures/model_errors.png)

## Results

On 4,313 sales that no model saw during training:

| Model | Average miss | Typical miss (median, % of the price) | R² |
| --- | --- | --- | --- |
| Median price for every house | $226,935 | 33.7% | −0.07 |
| Linear regression on the log of the price | $112,106 | 15.3% | 0.75 |
| Neural network, 2024 version | $89,748 | 12.1% | 0.84 |
| Same network, trained on the log of the price | $74,167 | 9.4% | 0.85 |
| Gradient-boosted trees on the log of the price | $65,270 | 8.2% | 0.90 |

The two network rows are averages of three training runs.

- **The target mattered.** Training on the log of the price instead of dollars cut the network's
  average miss by $15,600. The network itself is the same.
- **The network is not the best tool here.** Gradient-boosted trees, a standard choice for tables, miss
  by $65,270 on average.
- **Expensive houses are the hard part.** For houses under $1 million the best model is typically off
  by 7% to 10%. Above $1.5 million it is off by 15%, usually too low.

## How it is tested

The sales are split 60 / 20 / 20 into training, validation and test sets. The validation set decides
when a network stops training. A house that was sold twice always has both sales on the same side of
the split, so no model can remember a house it already saw.

The first version, from July 2024, used the test set as its validation set as well and reported an
average miss of $95,845. This version fixes that and adds the simpler models to compare against.

## Run it

```bash
git clone https://github.com/Ram22nov/ANN_House_Price.git
cd ANN_House_Price
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # Python 3.11 to 3.13
jupyter notebook ANN_House_Price.ipynb
```

The notebook takes about 9 minutes on a CPU. Most of that is the six network runs.

## Limits

One county and one year. The model says nothing about other places or later prices, and it cannot see
what a photo or a visit would show.

## Credits

This started as an exercise from the Udemy course *Complete TensorFlow 2 and Keras Deep Learning
Bootcamp*, which also supplied `data/kc_house_data.csv`. The data comes from public King County sales
records.
