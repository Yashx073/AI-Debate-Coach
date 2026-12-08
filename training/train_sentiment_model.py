"""Train the sentiment classifier from the prepared data."""

if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main("sentiment")
