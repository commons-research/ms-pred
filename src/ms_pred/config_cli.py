"""Typed config dataclasses as click options (ADR-0002).

A config dataclass is the only source of defaults. :func:`config_options` turns its fields into
click options (one flag per field, kebab-case, ``--x/--no-x`` for booleans, help from the field's
``metadata["help"]``). :func:`resolve_configs` then layers the values: dataclass defaults, then a
``--config`` YAML, then flags given on the command line or through an option's environment
variable.

Supported field types: ``bool``, ``int``, ``float``, ``str``, ``pathlib.Path``, ``Literal[...]`` of
strings, ``int | Literal[...]`` (a count or a keyword such as ``auto``), and ``tuple[str, ...]``
(a repeatable flag; a list in YAML). A field without a default is
required: when neither the YAML nor a flag sets it, it gets the flag's empty value (``()`` for a
tuple), and the dataclass's own ``__post_init__`` decides whether that is an error.

This module stays free of heavy imports: options are generated when the CLI is imported.
"""
import dataclasses
import difflib
import types
import typing
from pathlib import Path

import click
import yaml
from click.core import ParameterSource


class ConfigError(click.UsageError):
    """A config value is unknown or has the wrong type."""


def _fields(config_cls):
    hints = typing.get_type_hints(config_cls)
    return [(f, hints[f.name]) for f in dataclasses.fields(config_cls)]


def _is_str_tuple(tp) -> bool:
    return typing.get_origin(tp) is tuple and typing.get_args(tp) == (str, ...)


def _int_or_choices(tp):
    """The choices of an ``int | Literal[...]`` field, else None."""
    args = typing.get_args(tp)
    if (typing.get_origin(tp) in (typing.Union, types.UnionType) and len(args) == 2 and args[0] is int
            and typing.get_origin(args[1]) is typing.Literal):
        return typing.get_args(args[1])
    return None


class _IntOrChoice(click.ParamType):
    def __init__(self, choices):
        self.choices = choices
        self.name = "|".join(("INTEGER", *choices))

    def convert(self, value, param, ctx):
        if value in self.choices or (isinstance(value, int) and not isinstance(value, bool)):
            return value
        try:
            return int(value)
        except ValueError:
            self.fail(f"{value!r} is not an integer or one of {list(self.choices)}.", param, ctx)


def _click_type(tp):
    if typing.get_origin(tp) is typing.Literal:
        return click.Choice(typing.get_args(tp))
    if (choices := _int_or_choices(tp)) is not None:
        return _IntOrChoice(choices)
    if tp is Path:
        return click.Path(path_type=Path)
    if _is_str_tuple(tp):
        return click.STRING
    if tp in (int, float, str):
        return tp
    raise TypeError(f"Unsupported config field type {tp!r}.")


def _has_default(field) -> bool:
    return field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING


def _default(field):
    return field.default if field.default is not dataclasses.MISSING else field.default_factory()


def _option(field, tp):
    """Return a click option decorator for one config field."""
    flag = field.name.replace("_", "-")
    attrs = {"help": field.metadata.get("help"), "envvar": field.metadata.get("envvar"),
             "show_envvar": bool(field.metadata.get("envvar"))}
    if _has_default(field):
        attrs.update(default=_default(field), show_default=True)
    else:
        attrs["help"] = f"{attrs['help'] or ''} [required]".strip()
    if tp is bool:
        return click.option(f"--{flag}/--no-{flag}", field.name, **attrs)
    return click.option(f"--{flag}", field.name, type=_click_type(tp), multiple=_is_str_tuple(tp), **attrs)


def config_options(*config_classes):
    """Decorate a click command with one option per field of ``config_classes``."""
    names = [f.name for cls in config_classes for f in dataclasses.fields(cls)]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"Config fields defined more than once: {sorted(duplicates)}.")
    options = [_option(f, tp) for cls in config_classes for f, tp in _fields(cls)]

    def decorator(command):
        for option in reversed(options):
            command = option(command)
        return command

    return decorator


_EXPLICIT = {ParameterSource.COMMANDLINE, ParameterSource.ENVIRONMENT}


def _fixed_param(name: str) -> str:
    return f"fixed_{name}"


def fixed_options(config_cls):
    """Decorate a click command with hidden flags for fields of ``config_cls`` that it does not accept.

    The flags exist only so that :func:`reject_fixed` can name them; the values are ignored.
    """
    options = []
    for field, tp in _fields(config_cls):
        flag = field.name.replace("_", "-")
        decls = [f"--{flag}/--no-{flag}"] if tp is bool else [f"--{flag}"]
        options.append(click.option(*decls, _fixed_param(field.name), hidden=True, default=None))

    def decorator(command):
        for option in reversed(options):
            command = option(command)
        return command

    return decorator


def reject_fixed(ctx: click.Context, yaml_values: dict, config_cls, reason: str) -> None:
    """Raise :class:`ConfigError` if a flag or YAML key sets a field of ``config_cls``."""
    given = [f.name for f in dataclasses.fields(config_cls)
             if f.name in yaml_values or ctx.get_parameter_source(_fixed_param(f.name)) in _EXPLICIT]
    if given:
        raise ConfigError(f"{reason} Remove: {', '.join(given)}.")


def _yaml_value(name: str, value, tp):
    """Check a YAML value against a field type; return it in the field's type."""
    def wrong(expected):
        return ConfigError(f"Config key {name!r} must be {expected}, got {value!r}.")

    if tp is bool:
        if not isinstance(value, bool):
            raise wrong("true or false")
        return value
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise wrong("an integer")
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise wrong("a number")
        return float(value)
    if tp is str:
        if not isinstance(value, str):
            raise wrong("a string")
        return value
    if tp is Path:
        if not isinstance(value, str):
            raise wrong("a path")
        return Path(value)
    if typing.get_origin(tp) is typing.Literal:
        if value not in typing.get_args(tp):
            raise wrong(f"one of {list(typing.get_args(tp))}")
        return value
    if (choices := _int_or_choices(tp)) is not None:
        if value not in choices and (isinstance(value, bool) or not isinstance(value, int)):
            raise wrong(f"an integer or one of {list(choices)}")
        return value
    if _is_str_tuple(tp):
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise wrong("a list of strings")
        return tuple(value)
    raise TypeError(f"Unsupported config field type {tp!r}.")


def read_config_yaml(path) -> dict:
    """Read a flat YAML mapping of config field names to values."""
    with open(path) as handle:
        values = yaml.safe_load(handle)
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ConfigError(f"{path} must contain a YAML mapping of config keys to values.")
    return values


def resolve_configs(ctx: click.Context, yaml_values: dict, *config_classes):
    """Build one instance per config class from defaults < ``yaml_values`` < command-line flags.

    Raises :class:`ConfigError` for unknown YAML keys and YAML values of the wrong type.
    """
    known = {f.name: (cls, f, tp) for cls in config_classes for f, tp in _fields(cls)}
    unknown = sorted(set(yaml_values) - set(known))
    if unknown:
        hints = [f"{key!r} (did you mean {match[0]!r}?)" if (match := difflib.get_close_matches(key, known, 1))
                 else repr(key) for key in unknown]
        raise ConfigError(f"Unknown config key(s): {', '.join(hints)}.")
    values = {cls: {} for cls in config_classes}
    for name, (cls, field, tp) in known.items():
        if ctx.get_parameter_source(name) in _EXPLICIT:
            values[cls][name] = ctx.params[name]
        elif name in yaml_values:
            values[cls][name] = _yaml_value(name, yaml_values[name], tp)
        elif not _has_default(field):
            values[cls][name] = ctx.params[name]
    return tuple(cls(**values[cls]) for cls in config_classes)


def write_config_yaml(path, *configs) -> None:
    """Write config instances as one flat YAML mapping that ``--config`` reads back."""
    def plain(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return list(value)
        return value

    values = {f.name: plain(getattr(c, f.name)) for c in configs for f in dataclasses.fields(c)}
    with open(path, "w") as handle:
        yaml.safe_dump(values, handle, sort_keys=False)
