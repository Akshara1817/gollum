import typer

from .gollum import gollum

app = typer.Typer()
app.command()(gollum)


if __name__ == "__main__":
    app()