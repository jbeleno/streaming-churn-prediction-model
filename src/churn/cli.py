"""Command line: ``churn reproduce``, ``churn plan``, ``churn explain`` and ``churn demo``."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import sys
from pathlib import Path

import pandas as pd

from churn.campaign import Campaign, call_list
from churn.dataset import ROOT, SCORECARD_JSON, TRAIN_CSV
from churn.explain import explain, warning_signs
from churn.numbers import number, percent
from churn.reading import read_customers
from churn.schema import ID, SchemaError, validate
from churn.scorecard import Scorecard
from churn.wording import VARIABLES

log = logging.getLogger(__name__)


def main(arguments: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    options = _parser().parse_args(arguments)
    try:
        return int(options.run(options))
    except SchemaError as error:
        print("No se puede usar la tabla:", *error.problems, sep="\n  - ", file=sys.stderr)
    except FileNotFoundError as error:
        print(f"Error: no existe {error.filename}", file=sys.stderr)
    except IsADirectoryError as error:
        print(f"Error: {error.filename} es una carpeta, no un archivo", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
    return 2


def reproduce(options: argparse.Namespace) -> int:
    """Train, evaluate and write the model and its report."""
    from churn.reproduce import reproduce as run

    # A trial must not replace the published model with a worse one.
    output = options.output or (Path("prueba") if options.sample else ROOT)
    run(options.train_csv, output, options.threads, _campaign(options), options.sample)
    return 0


def plan(options: argparse.Namespace) -> int:
    """Write the call list and print what it is expected to leave."""
    if options.output.resolve() == options.input.resolve():
        raise ValueError("la lista pisaría tu tabla de clientes; pon otro nombre en --output")
    if not options.output.parent.is_dir():
        raise ValueError(f"no existe la carpeta {options.output.parent}")
    scorecard = Scorecard.load(options.model)
    table = _customers(options.input, scorecard)
    campaign = _campaign(options)
    ranked = call_list(table, scorecard, campaign, options.churn_rate)
    ranked["reasons"] = warning_signs(ranked, scorecard)
    keys = [ID] if ID in ranked else []
    columns = [*keys, "call", "churn_probability", "expected_profit", "reasons"]
    ranked.to_csv(options.output, index=False, columns=columns)

    called = ranked[ranked["call"]]
    print(
        f"Llama a {number(len(called))} de {number(len(ranked))} clientes "
        f"(riesgo de más del {percent(campaign.threshold, 1)})."
    )
    print(f"Ganancia esperada: {number(called['expected_profit'].sum())}")
    print(f"Llamando a todos: {number(ranked['expected_profit'].sum())}")
    print(f"Escrito {options.output}")
    return 0


def explain_customer(options: argparse.Namespace) -> int:
    """Print the reasons behind the risk of one customer."""
    scorecard = Scorecard.load(options.model)
    table = _customers(options.input, scorecard, (ID,))
    customer = table[table[ID] == options.customer]
    if len(customer) != 1:
        raise ValueError(f"hay {len(customer)} clientes con id {options.customer}")
    risk = scorecard.probability(customer, options.churn_rate)[0]
    print(f"Cliente {options.customer}: {percent(risk)} de riesgo de irse")
    for reason in explain(customer, scorecard, options.churn_rate):
        sign = "+" if reason.weight > 0 else "-"
        name = f"{VARIABLES[reason.variable]}: {reason.group}"
        print(f"  {sign} {name:<52} sin esto, {percent(reason.risk_without)}")
    return 0


def demo(options: argparse.Namespace) -> int:
    """Open the demo in the browser."""
    with socket.socket() as probe:
        if probe.connect_ex(("localhost", options.port)) == 0:
            raise ValueError(
                f"el puerto {options.port} está ocupado: cierra la otra demo o pon otro --port"
            )
    # Streamlit reads its settings from the current folder: without them it answers the network.
    os.chdir(ROOT)
    from streamlit.web import cli

    page = ROOT / "app" / "main.py"
    print(f"Demo en http://localhost:{options.port} (Ctrl+C para cerrarla)", flush=True)
    # In this same process: closing the command has to free the port.
    cli.main(["run", str(page), f"--server.port={options.port}"], prog_name="churn demo")
    return 0


def _customers(path: Path, scorecard: Scorecard, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    table = read_customers(path)
    validate(table, (*scorecard.inputs, *extra))
    return table


def _campaign(options: argparse.Namespace) -> Campaign:
    return Campaign(options.cost, options.value, options.success)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="churn", description="A quién llamar antes de que se vaya, y si compensa."
    )
    commands = parser.add_subparsers(required=True, metavar="orden")

    command = commands.add_parser(
        "reproduce", help="entrena, compara y escribe el modelo y su informe"
    )
    command.add_argument("--train-csv", type=Path, default=TRAIN_CSV)
    command.add_argument(
        "--output",
        type=Path,
        help="carpeta para models/ y docs/ (por defecto, el repositorio; con --sample, prueba/)",
    )
    command.add_argument("--threads", type=int, default=4, help="núcleos que usa (por defecto, 4)")
    command.add_argument("--sample", type=int, help="usa solo estas filas, para probar")
    _add_campaign(command)
    command.set_defaults(run=reproduce)

    command = commands.add_parser("plan", help="escribe la lista de llamadas")
    _add_model(command)
    command.add_argument("--output", type=Path, default=Path("calls.csv"))
    _add_campaign(command)
    command.set_defaults(run=plan)

    command = commands.add_parser("explain", help="los motivos del riesgo de un cliente")
    _add_model(command)
    command.add_argument("--customer", required=True, help="su customer_id")
    command.set_defaults(run=explain_customer)

    command = commands.add_parser("demo", help="abre la demo en el navegador")
    command.add_argument("--port", type=_port, default=8501)
    command.set_defaults(run=demo)
    return parser


def _port(text: str) -> int:
    number = int(text)
    if not 0 < number < 65_536:
        raise argparse.ArgumentTypeError("tiene que ir de 1 a 65535")
    return number


def _add_model(command: argparse.ArgumentParser) -> None:
    command.add_argument("--input", type=Path, required=True, help="CSV con un cliente por fila")
    command.add_argument("--model", type=Path, default=SCORECARD_JSON)
    command.add_argument(
        "--churn-rate", type=float, help="parte de tus clientes que se va de verdad, como 0.05"
    )


def _add_campaign(command: argparse.ArgumentParser) -> None:
    defaults = Campaign()
    command.add_argument(
        "--cost", type=float, default=defaults.contact_cost, help="lo que cuesta una llamada"
    )
    command.add_argument(
        "--value",
        type=float,
        default=defaults.customer_value,
        help="lo que deja un cliente que se queda",
    )
    command.add_argument(
        "--success",
        type=float,
        default=defaults.success_rate,
        help="parte de los que se iban que se queda si llamas",
    )
