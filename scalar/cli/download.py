"""Command that downloads the published models and tables."""

from __future__ import annotations

from argparse import ArgumentParser

from scalar.utils.download import MODELS, TABLES, download_data, download_model


def main() -> None:
    """Download published models before they are used."""
    parser = ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "names",
        nargs="+",
        metavar="NAME",
        help="name of a model, or 'all' for the six models in the README and the "
        "reference tables",
    )
    for name in parser.parse_args().names:
        if name == "all":
            for model in MODELS:
                print(download_model(model))
            for table in TABLES:
                print(download_data(table))
        else:
            print(download_model(name))


if __name__ == "__main__":
    main()
