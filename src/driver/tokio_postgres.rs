//! Native tokio-postgres backend for sea-orm.
//!
//! Accepts a `ClientFactory` closure that produces owned `tokio_postgres::Client`
//! connections, making the transport layer (TCP, vsock, etc.) the caller's concern.
//! This is the hook point for AWS Nitro Enclave vsock connections via `nitro-client`.
//!
//! # Usage
//!
//! ```rust,ignore
//! use sea_orm::{Database, DatabaseConnection};
//! use sea_orm::driver::tokio_postgres::TokioPostgresPoolConnection;
//!
//! // Build a factory that creates vsock-backed connections via nitro-client
//! let factory = TokioPostgresPoolConnection::factory_from_config(pg_config, transport, tls);
//! let db: DatabaseConnection = Database::connect_with_tokio_postgres(factory).await?;
//! ```

use std::{future::Future, pin::Pin, sync::Arc};

use sea_query::Values;
use tracing::instrument;

use crate::{
    AccessMode, DatabaseConnection, DatabaseConnectionType, DatabaseTransaction, DbBackend, DbErr,
    ExecResult, IsolationLevel, QueryResult, Statement, error::*,
};

use crate::executor::{ExecResultHolder, QueryResultRow};

/// A factory closure that creates an owned [`tokio_postgres::Client`].
///
/// Called once per query or transaction begin. The factory encapsulates the
/// full connection setup: transport (TCP/vsock), TLS, and authentication.
pub type ClientFactory = Arc<
    dyn Fn() -> Pin<Box<dyn Future<Output = Result<tokio_postgres::Client, DbErr>> + Send>>
        + Send
        + Sync,
>;

/// A sea-orm connection backed by a tokio-postgres [`ClientFactory`].
///
/// Clone is cheap — it only clones the inner `Arc`.
#[derive(Clone)]
pub struct TokioPostgresPoolConnection {
    pub(crate) factory: ClientFactory,
}

impl std::fmt::Debug for TokioPostgresPoolConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokioPostgresPoolConnection")
    }
}

impl TokioPostgresPoolConnection {
    /// Wrap a factory closure.
    pub fn new(factory: ClientFactory) -> Self {
        Self { factory }
    }

    async fn acquire(&self) -> Result<tokio_postgres::Client, DbErr> {
        (self.factory)().await
    }

    /// Execute a [`Statement`] and return the number of rows affected.
    #[instrument(level = "trace")]
    pub async fn execute(&self, stmt: Statement) -> Result<ExecResult, DbErr> {
        let client = self.acquire().await?;
        let params = sea_values_to_pg_params(stmt.values.unwrap_or_else(|| sea_query::Values(vec![])));
        let param_refs = as_param_refs(&params);
        client
            .execute(stmt.sql.as_str(), &param_refs)
            .await
            .map(|n| ExecResult {
                result: ExecResultHolder::TokioPostgres(n),
            })
            .map_err(pg_err_to_query_err)
    }

    /// Execute a raw SQL string with no parameters.
    #[instrument(level = "trace")]
    pub async fn execute_unprepared(&self, sql: &str) -> Result<ExecResult, DbErr> {
        let client = self.acquire().await?;
        client
            .execute(sql, &[])
            .await
            .map(|n| ExecResult {
                result: ExecResultHolder::TokioPostgres(n),
            })
            .map_err(pg_err_to_query_err)
    }

    /// Execute a [`Statement`] and return at most one row.
    #[instrument(level = "trace")]
    pub async fn query_one(&self, stmt: Statement) -> Result<Option<QueryResult>, DbErr> {
        let client = self.acquire().await?;
        let params = sea_values_to_pg_params(stmt.values.unwrap_or_else(|| sea_query::Values(vec![])));
        let param_refs = as_param_refs(&params);
        client
            .query_opt(stmt.sql.as_str(), &param_refs)
            .await
            .map(|opt| {
                opt.map(|row| QueryResult {
                    row: QueryResultRow::TokioPostgres(row),
                })
            })
            .map_err(pg_err_to_query_err)
    }

    /// Execute a [`Statement`] and return all matching rows.
    #[instrument(level = "trace")]
    pub async fn query_all(&self, stmt: Statement) -> Result<Vec<QueryResult>, DbErr> {
        let client = self.acquire().await?;
        let params = sea_values_to_pg_params(stmt.values.unwrap_or_else(|| sea_query::Values(vec![])));
        let param_refs = as_param_refs(&params);
        client
            .query(stmt.sql.as_str(), &param_refs)
            .await
            .map(|rows| {
                rows.into_iter()
                    .map(|row| QueryResult {
                        row: QueryResultRow::TokioPostgres(row),
                    })
                    .collect()
            })
            .map_err(pg_err_to_query_err)
    }

    /// Acquire a client and begin a transaction.
    #[instrument(level = "trace")]
    pub async fn begin(
        &self,
        isolation_level: Option<IsolationLevel>,
        access_mode: Option<AccessMode>,
    ) -> Result<DatabaseTransaction, DbErr> {
        let client = self.acquire().await?;
        DatabaseTransaction::new_tokio_postgres(client, None, isolation_level, access_mode).await
    }

    /// Acquire a client, begin a transaction, run the callback, and commit or rollback.
    #[instrument(level = "trace", skip(callback))]
    pub async fn transaction<F, T, E>(
        &self,
        callback: F,
        isolation_level: Option<IsolationLevel>,
        access_mode: Option<AccessMode>,
    ) -> Result<T, crate::TransactionError<E>>
    where
        F: for<'b> FnOnce(
                &'b DatabaseTransaction,
            ) -> Pin<Box<dyn Future<Output = Result<T, E>> + Send + 'b>>
            + Send,
        T: Send,
        E: std::fmt::Display + std::fmt::Debug + Send,
    {
        let client = self.acquire().await?;
        let tx =
            DatabaseTransaction::new_tokio_postgres(client, None, isolation_level, access_mode)
                .await
                .map_err(crate::TransactionError::Connection)?;
        tx.run(callback).await
    }

    /// Check that the connection is alive.
    pub async fn ping(&self) -> Result<(), DbErr> {
        let client = self.acquire().await?;
        client
            .simple_query("SELECT 1")
            .await
            .map(|_| ())
            .map_err(|e| DbErr::Conn(RuntimeErr::Internal(e.to_string())))
    }

    /// Close is a no-op: each acquired client owns its connection and closes on drop.
    pub async fn close_by_ref(&self) -> Result<(), DbErr> {
        Ok(())
    }
}

/// Converts a sea-query `Values` list to boxed tokio-postgres `ToSql` params.
///
/// Unsigned types are widened to the next signed integer size since
/// tokio-postgres has no unsigned integer wire types.
pub(crate) fn sea_values_to_pg_params(
    values: Values,
) -> Vec<Box<dyn tokio_postgres::types::ToSql + Sync + Send>> {
    values.0.into_iter().map(sea_value_to_pg_param).collect()
}

fn sea_value_to_pg_param(v: sea_query::Value) -> Box<dyn tokio_postgres::types::ToSql + Sync + Send> {
    use sea_query::Value;
    match v {
        Value::Bool(v) => Box::new(v),
        // tokio-postgres has no i8 wire type; widen to i16
        Value::TinyInt(v) => Box::new(v.map(|i| i as i16)),
        Value::SmallInt(v) => Box::new(v),
        Value::Int(v) => Box::new(v),
        Value::BigInt(v) => Box::new(v),
        // Unsigned widened to next signed size
        Value::TinyUnsigned(v) => Box::new(v.map(|i| i as i16)),
        Value::SmallUnsigned(v) => Box::new(v.map(|i| i as i32)),
        Value::Unsigned(v) => Box::new(v.map(|i| i as i64)),
        // Saturate u64 into i64; application should avoid values > i64::MAX
        Value::BigUnsigned(v) => Box::new(v.map(|i| i as i64)),
        Value::Float(v) => Box::new(v),
        Value::Double(v) => Box::new(v),
        Value::String(v) => Box::new(v.map(|s| s.to_string())),
        Value::Char(v) => Box::new(v.map(|c| c.to_string())),
        Value::Bytes(v) => Box::new(v.map(|b| Vec::from(b))),
        #[cfg(feature = "with-json")]
        Value::Json(v) => Box::new(v.map(|j| *j)),
        #[cfg(feature = "with-uuid")]
        Value::Uuid(v) => Box::new(v),
        #[cfg(feature = "with-chrono")]
        Value::ChronoDate(v) => Box::new(v),
        #[cfg(feature = "with-chrono")]
        Value::ChronoTime(v) => Box::new(v),
        #[cfg(feature = "with-chrono")]
        Value::ChronoDateTime(v) => Box::new(v),
        #[cfg(feature = "with-chrono")]
        Value::ChronoDateTimeUtc(v) => Box::new(v),
        #[cfg(feature = "with-chrono")]
        Value::ChronoDateTimeLocal(v) => Box::new(v.map(|dt| dt.with_timezone(&chrono::Utc))),
        #[cfg(feature = "with-chrono")]
        Value::ChronoDateTimeWithTimeZone(v) => Box::new(v),
        // Fallback for types not yet mapped (time, decimal, etc.) — null placeholder
        #[allow(unreachable_patterns)]
        _ => Box::new(Option::<i32>::None),
    }
}

/// Converts a vec of boxed params to a slice of trait-object references.
///
/// The explicit return type in the closure coerces `dyn ToSql + Send + Sync` to `dyn ToSql + Sync`,
/// which is a valid unsized coercion (auto-traits can be dropped from trait objects).
pub(crate) fn as_param_refs(
    params: &[Box<dyn tokio_postgres::types::ToSql + Sync + Send>],
) -> Vec<&(dyn tokio_postgres::types::ToSql + Sync)> {
    params
        .iter()
        .map(|p| -> &(dyn tokio_postgres::types::ToSql + Sync) { p.as_ref() })
        .collect()
}

pub(crate) fn pg_err_to_query_err(e: tokio_postgres::Error) -> DbErr {
    DbErr::Query(RuntimeErr::Internal(e.to_string()))
}

pub(crate) fn pg_err_to_exec_err(e: tokio_postgres::Error) -> DbErr {
    DbErr::Exec(RuntimeErr::Internal(e.to_string()))
}

// ── DatabaseTransaction constructor ─────────────────────────────────────────

impl DatabaseTransaction {
    /// Begin a transaction on an owned tokio-postgres [`Client`].
    ///
    /// Sends `BEGIN [ISOLATION LEVEL ...] [READ WRITE | READ ONLY]` directly.
    /// The client is moved into the transaction's [`InnerConnection`] and
    /// lives for the transaction's duration.
    pub(crate) async fn new_tokio_postgres(
        client: tokio_postgres::Client,
        metric_callback: Option<crate::metric::Callback>,
        isolation_level: Option<IsolationLevel>,
        access_mode: Option<AccessMode>,
    ) -> Result<DatabaseTransaction, DbErr> {
        use futures_util::lock::Mutex;
        use crate::InnerConnection;

        let conn = Arc::new(Mutex::new(InnerConnection::TokioPostgres(client)));
        Self::begin(
            conn,
            DbBackend::Postgres,
            metric_callback,
            isolation_level,
            access_mode,
            None,
        )
        .await
    }
}

// ── DatabaseConnection From impl ─────────────────────────────────────────────

impl From<TokioPostgresPoolConnection> for DatabaseConnection {
    fn from(conn: TokioPostgresPoolConnection) -> Self {
        DatabaseConnectionType::TokioPostgresPoolConnection(conn).into()
    }
}
