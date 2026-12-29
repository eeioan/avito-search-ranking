"""Запуск решения.

python run.py features          посчитать признаки
python run.py validate --day 4  проверить модели на отложенном дне
python run.py train             обучить на всех днях и предсказать test
python run.py submit            собрать submission.csv и submission-top10.txt
python run.py all               признаки, обучение и ответ подряд
"""
import argparse
from pathlib import Path

from src import dataset, model, submission
from src.config import DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["features", "validate", "train", "submit", "all"])
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="папка с файлами организаторов")
    parser.add_argument("--day", type=int, choices=range(5), default=4, help="отложенный день для validate")
    args = parser.parse_args()

    if args.step in ("features", "all"):
        dataset.build_features(args.data)
    if args.step == "validate":
        model.validate(args.day)
    if args.step in ("train", "all"):
        model.train_and_predict()
    if args.step in ("submit", "all"):
        submission.make_submission(args.data)


if __name__ == "__main__":
    main()
