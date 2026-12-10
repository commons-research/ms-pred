"""The ``ms-pred`` command line: one click group, organized by model."""
import click

from ms_pred import __version__
from ms_pred.cfmid.cli import cfmid
from ms_pred.glacier.cli import glacier
from ms_pred.model_registry import MODEL_REGISTRY


@click.group()
def main():
    """Simulate tandem mass spectra."""


@main.command()
def version():
    """Print the package version and each model's version."""
    click.echo(f"ms_pred {__version__}")
    for name, info in MODEL_REGISTRY.items():
        click.echo(f"{name} {info['version']}")


main.add_command(glacier)
main.add_command(cfmid)
