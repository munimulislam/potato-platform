import logging

import psycopg
from fastapi import Request
from psycopg.conninfo import make_conninfo
from psycopg_pool import ConnectionPool

from solanumai.settings import Settings


def _conninfo(
    settings: Settings, user: str, password: str, read_only: bool = False
) -> str:
    options = "-c statement_timeout=30000"

    if read_only:
        options += " -c default_transaction_read_only=on"

    return make_conninfo(
        host=settings.db_host,
        port=settings.db_port,
        dbname=settings.db_name,
        user=user,
        password=password,
        sslmode=settings.db_sslmode,
        application_name="solanumai",
        options=options,
    )


def create_db_pool(settings: Settings) -> ConnectionPool:
    conninfo = _conninfo(
        settings, settings.app_user, settings.app_password.get_secret_value()
    )
    return ConnectionPool(conninfo=conninfo, min_size=1, max_size=5, open=False)


def create_read_only_db_pool(settings: Settings) -> ConnectionPool:
    conninfo = _conninfo(
        settings,
        settings.agent_user,
        settings.agent_password.get_secret_value(),
        read_only=True,
    )
    return ConnectionPool(conninfo=conninfo, min_size=1, max_size=3, open=False)


def ensure_app_schema(settings: Settings, schema_sql: str) -> bool:
    """Create the app tables if they are missing (idempotent).

    Runs as app_owner, who owns schema `app`; the default privileges in
    docker/postgres/init.sql give the app role access to the new tables.
    Returns False (and logs) instead of raising, so the app still starts.
    """
    conninfo = _conninfo(
        settings,
        settings.app_owner_user,
        settings.app_owner_password.get_secret_value(),
    )
    try:
        with psycopg.connect(conninfo, autocommit=True) as conn:
            conn.execute(schema_sql)
        return True
    except psycopg.Error:
        logging.getLogger(__name__).exception(
            "Could not create the app tables as %s", settings.app_owner_user
        )
        return False


def get_conn(request: Request):
    with request.app.state.db_pool.connection() as conn:
        yield conn
