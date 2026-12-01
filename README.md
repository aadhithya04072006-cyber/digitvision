# DigitVision

A website that reads handwritten digits (0-9) and capital letters (A-Z).
Draw on the board and a CNN predicts what you wrote.

## Built with
- Python and Flask
- PyTorch
- HTML, CSS and JavaScript

## How to run
You need Python 3.10 or newer.

1. `pip install -r requirements.txt`
2. `python train_all.py` (run once; downloads the datasets and trains the models, which can take a long time without a GPU)
3. `python app.py`
4. Open http://127.0.0.1:5000

Trained model files are not included in this repository.
