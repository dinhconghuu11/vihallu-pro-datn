-- =============================================================================
-- ViHallu Enterprise v2.0 — Initial PostgreSQL 16 Schema & Row-Level Security
-- Migration: 001_init.sql
-- =============================================================================

BEGIN;

CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- -----------------------------------------------------------------------------
-- Helper functions for tenant RLS & automatic updated_at timestamps
-- -----------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION app_current_tenant_id()
RETURNS UUID
LANGUAGE sql
STABLE
AS $$
    SELECT NULLIF(current_setting('app.current_tenant_id', true), '')::uuid;
$$;

CREATE OR REPLACE FUNCTION trigger_set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

-- -----------------------------------------------------------------------------
-- 1. tenants
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tenants (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name                VARCHAR(255) NOT NULL,
    slug                VARCHAR(128) NOT NULL UNIQUE,
    plan                VARCHAR(64) NOT NULL DEFAULT 'starter',
    rate_limit_rps      INTEGER NOT NULL DEFAULT 10 CHECK (rate_limit_rps > 0),
    monthly_quota_calls BIGINT NOT NULL DEFAULT 100000 CHECK (monthly_quota_calls >= 0),
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

DROP TRIGGER IF EXISTS trg_tenants_updated_at ON tenants;
CREATE TRIGGER trg_tenants_updated_at
    BEFORE UPDATE ON tenants
    FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 2. users
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    email           VARCHAR(320) NOT NULL UNIQUE,
    full_name       VARCHAR(255) NOT NULL,
    password_hash   TEXT NOT NULL,
    role            VARCHAR(64) NOT NULL DEFAULT 'member'
                        CHECK (role IN ('owner', 'admin', 'auditor', 'member')),
    scopes          JSONB NOT NULL DEFAULT '["guardrail:verify","batches:read","batches:write","feedback:write","policies:read"]'::jsonb,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    last_login_at   TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_users_tenant_id ON users (tenant_id);

DROP TRIGGER IF EXISTS trg_users_updated_at ON users;
CREATE TRIGGER trg_users_updated_at
    BEFORE UPDATE ON users
    FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 3. api_keys (stores key_prefix + key_sha256 + partial index on active keys)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS api_keys (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id               UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    created_by_user_id      UUID REFERENCES users(id) ON DELETE SET NULL,
    name                    VARCHAR(255) NOT NULL,
    key_prefix              VARCHAR(24) NOT NULL,
    key_sha256              CHAR(64) NOT NULL,
    scopes                  JSONB NOT NULL DEFAULT '["guardrail:verify","batches:read","batches:write","feedback:write"]'::jsonb,
    rate_limit_rps_override INTEGER CHECK (rate_limit_rps_override IS NULL OR rate_limit_rps_override > 0),
    expires_at              TIMESTAMPTZ,
    last_used_at            TIMESTAMPTZ,
    revoked_at              TIMESTAMPTZ,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Partial unique index for fast active-key lookup when revoked_at IS NULL
CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_active_sha256
    ON api_keys (key_sha256)
    WHERE revoked_at IS NULL;

CREATE INDEX IF NOT EXISTS idx_api_keys_tenant_active
    ON api_keys (tenant_id, key_prefix)
    WHERE revoked_at IS NULL;

-- -----------------------------------------------------------------------------
-- 4. domain_policies (STRICT / BALANCED / CUSTOM, thresholds, fail_mode)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS domain_policies (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id       UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    name            VARCHAR(128) NOT NULL DEFAULT 'default',
    preset          VARCHAR(32) NOT NULL DEFAULT 'BALANCED'
                        CHECK (preset IN ('STRICT', 'BALANCED', 'CUSTOM')),
    tau_intrinsic   DOUBLE PRECISION NOT NULL DEFAULT 0.45
                        CHECK (tau_intrinsic >= 0.05 AND tau_intrinsic <= 0.95),
    tau_extrinsic   DOUBLE PRECISION NOT NULL DEFAULT 0.55
                        CHECK (tau_extrinsic >= 0.05 AND tau_extrinsic <= 0.95),
    fail_mode       VARCHAR(32) NOT NULL DEFAULT 'FAIL_CLOSED'
                        CHECK (fail_mode IN ('FAIL_OPEN', 'FAIL_CLOSED')),
    is_default      BOOLEAN NOT NULL DEFAULT TRUE,
    description     TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_domain_policies_tenant_name UNIQUE (tenant_id, name)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_domain_policies_tenant_default
    ON domain_policies (tenant_id)
    WHERE is_default = TRUE;

DROP TRIGGER IF EXISTS trg_domain_policies_updated_at ON domain_policies;
CREATE TRIGGER trg_domain_policies_updated_at
    BEFORE UPDATE ON domain_policies
    FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 5. audit_logs (only PII-scrubbed payloads are persisted)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit_logs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id           UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    request_id          UUID NOT NULL,
    actor_type          VARCHAR(32) NOT NULL
                            CHECK (actor_type IN ('api_key', 'jwt_user', 'batch_worker')),
    actor_id            UUID,
    context_hash        CHAR(64) NOT NULL,
    scrubbed_context    TEXT NOT NULL,
    scrubbed_prompt     TEXT NOT NULL,
    scrubbed_response   TEXT NOT NULL,
    verdict             VARCHAR(32) NOT NULL
                            CHECK (verdict IN ('PASS', 'WARN_EXTRINSIC', 'BLOCK_INTRINSIC')),
    overall_label       VARCHAR(32) NOT NULL
                            CHECK (overall_label IN ('NO', 'INTRINSIC', 'EXTRINSIC')),
    confidence          DOUBLE PRECISION NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    probabilities       JSONB NOT NULL,
    claims              JSONB NOT NULL DEFAULT '[]'::jsonb,
    model_version       VARCHAR(128) NOT NULL,
    policy_preset       VARCHAR(32) NOT NULL,
    pii_redacted        BOOLEAN NOT NULL DEFAULT TRUE,
    pii_entities_found  INTEGER NOT NULL DEFAULT 0 CHECK (pii_entities_found >= 0),
    cache_hit           BOOLEAN NOT NULL DEFAULT FALSE,
    latency_ms          DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (latency_ms >= 0.0),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created
    ON audit_logs (tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_audit_logs_request_id
    ON audit_logs (tenant_id, request_id);
CREATE INDEX IF NOT EXISTS idx_audit_logs_context_hash
    ON audit_logs (tenant_id, context_hash);

-- -----------------------------------------------------------------------------
-- 6. batch_jobs
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS batch_jobs (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id               UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    created_by_id           UUID,
    filename                VARCHAR(512) NOT NULL,
    input_object_key        TEXT NOT NULL,
    result_object_key       TEXT,
    status                  VARCHAR(32) NOT NULL DEFAULT 'QUEUED'
                                CHECK (status IN ('QUEUED', 'RUNNING', 'COMPLETED', 'FAILED')),
    model_version           VARCHAR(128) NOT NULL,
    policy_config           JSONB NOT NULL,
    total_rows              INTEGER NOT NULL DEFAULT 0 CHECK (total_rows >= 0),
    processed_rows          INTEGER NOT NULL DEFAULT 0 CHECK (processed_rows >= 0),
    pass_count              INTEGER NOT NULL DEFAULT 0 CHECK (pass_count >= 0),
    warn_extrinsic_count    INTEGER NOT NULL DEFAULT 0 CHECK (warn_extrinsic_count >= 0),
    block_intrinsic_count   INTEGER NOT NULL DEFAULT 0 CHECK (block_intrinsic_count >= 0),
    macro_f1                DOUBLE PRECISION CHECK (macro_f1 IS NULL OR (macro_f1 >= 0.0 AND macro_f1 <= 1.0)),
    accuracy                DOUBLE PRECISION CHECK (accuracy IS NULL OR (accuracy >= 0.0 AND accuracy <= 1.0)),
    confusion_matrix        JSONB,
    error_message           TEXT,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_batch_jobs_tenant_created
    ON batch_jobs (tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_batch_jobs_status
    ON batch_jobs (tenant_id, status);

DROP TRIGGER IF EXISTS trg_batch_jobs_updated_at ON batch_jobs;
CREATE TRIGGER trg_batch_jobs_updated_at
    BEFORE UPDATE ON batch_jobs
    FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 7. usage_meters
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS usage_meters (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id               UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    period_month            CHAR(7) NOT NULL,
    verify_calls            BIGINT NOT NULL DEFAULT 0 CHECK (verify_calls >= 0),
    batch_rows_processed    BIGINT NOT NULL DEFAULT 0 CHECK (batch_rows_processed >= 0),
    cache_hits              BIGINT NOT NULL DEFAULT 0 CHECK (cache_hits >= 0),
    blocked_calls           BIGINT NOT NULL DEFAULT 0 CHECK (blocked_calls >= 0),
    warned_calls            BIGINT NOT NULL DEFAULT 0 CHECK (warned_calls >= 0),
    total_latency_ms        DOUBLE PRECISION NOT NULL DEFAULT 0.0 CHECK (total_latency_ms >= 0.0),
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_usage_meters_tenant_period UNIQUE (tenant_id, period_month)
);

CREATE INDEX IF NOT EXISTS idx_usage_meters_tenant_period
    ON usage_meters (tenant_id, period_month);

DROP TRIGGER IF EXISTS trg_usage_meters_updated_at ON usage_meters;
CREATE TRIGGER trg_usage_meters_updated_at
    BEFORE UPDATE ON usage_meters
    FOR EACH ROW EXECUTE FUNCTION trigger_set_updated_at();

-- -----------------------------------------------------------------------------
-- 8. feedback_pool (context_hash CHAR(64) for anti-leakage retraining splits)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feedback_pool (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tenant_id               UUID NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    request_id              UUID,
    context_hash            CHAR(64) NOT NULL,
    scrubbed_context        TEXT NOT NULL,
    scrubbed_prompt         TEXT NOT NULL,
    scrubbed_response       TEXT NOT NULL,
    predicted_label         VARCHAR(32) NOT NULL
                                CHECK (predicted_label IN ('NO', 'INTRINSIC', 'EXTRINSIC')),
    corrected_label         VARCHAR(32) NOT NULL
                                CHECK (corrected_label IN ('NO', 'INTRINSIC', 'EXTRINSIC')),
    claim_index             INTEGER CHECK (claim_index IS NULL OR claim_index >= 0),
    notes                   TEXT,
    pii_redacted            BOOLEAN NOT NULL DEFAULT TRUE,
    exported_for_training   BOOLEAN NOT NULL DEFAULT FALSE,
    created_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_pool_tenant_context_hash
    ON feedback_pool (tenant_id, context_hash);
CREATE INDEX IF NOT EXISTS idx_feedback_pool_export_queue
    ON feedback_pool (tenant_id, exported_for_training, created_at);

-- -----------------------------------------------------------------------------
-- Row-Level Security (RLS): Strict tenant_id isolation on all business tables
-- -----------------------------------------------------------------------------
ALTER TABLE tenants         ENABLE ROW LEVEL SECURITY;
ALTER TABLE users           ENABLE ROW LEVEL SECURITY;
ALTER TABLE api_keys        ENABLE ROW LEVEL SECURITY;
ALTER TABLE domain_policies ENABLE ROW LEVEL SECURITY;
ALTER TABLE audit_logs      ENABLE ROW LEVEL SECURITY;
ALTER TABLE batch_jobs      ENABLE ROW LEVEL SECURITY;
ALTER TABLE usage_meters    ENABLE ROW LEVEL SECURITY;
ALTER TABLE feedback_pool   ENABLE ROW LEVEL SECURITY;

ALTER TABLE tenants         FORCE ROW LEVEL SECURITY;
ALTER TABLE users           FORCE ROW LEVEL SECURITY;
ALTER TABLE api_keys        FORCE ROW LEVEL SECURITY;
ALTER TABLE domain_policies FORCE ROW LEVEL SECURITY;
ALTER TABLE audit_logs      FORCE ROW LEVEL SECURITY;
ALTER TABLE batch_jobs      FORCE ROW LEVEL SECURITY;
ALTER TABLE usage_meters    FORCE ROW LEVEL SECURITY;
ALTER TABLE feedback_pool   FORCE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS tenant_isolation_tenants ON tenants;
CREATE POLICY tenant_isolation_tenants ON tenants
    USING (id = app_current_tenant_id())
    WITH CHECK (id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_users ON users;
CREATE POLICY tenant_isolation_users ON users
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_api_keys ON api_keys;
CREATE POLICY tenant_isolation_api_keys ON api_keys
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_domain_policies ON domain_policies;
CREATE POLICY tenant_isolation_domain_policies ON domain_policies
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_audit_logs ON audit_logs;
CREATE POLICY tenant_isolation_audit_logs ON audit_logs
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_batch_jobs ON batch_jobs;
CREATE POLICY tenant_isolation_batch_jobs ON batch_jobs
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_usage_meters ON usage_meters;
CREATE POLICY tenant_isolation_usage_meters ON usage_meters
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

DROP POLICY IF EXISTS tenant_isolation_feedback_pool ON feedback_pool;
CREATE POLICY tenant_isolation_feedback_pool ON feedback_pool
    USING (tenant_id = app_current_tenant_id())
    WITH CHECK (tenant_id = app_current_tenant_id());

-- Pre-auth helper for API key lookup before app.current_tenant_id is bound
CREATE OR REPLACE FUNCTION resolve_active_api_key(p_key_sha256 CHAR(64))
RETURNS TABLE (
    key_id                  UUID,
    tenant_id               UUID,
    key_prefix              VARCHAR(24),
    scopes                  JSONB,
    rate_limit_rps_override INTEGER,
    expires_at              TIMESTAMPTZ,
    tenant_rate_limit_rps   INTEGER,
    tenant_monthly_quota    BIGINT,
    tenant_is_active        BOOLEAN
)
LANGUAGE sql
SECURITY DEFINER
SET search_path = public
AS $$
    SELECT
        ak.id,
        ak.tenant_id,
        ak.key_prefix,
        ak.scopes,
        ak.rate_limit_rps_override,
        ak.expires_at,
        t.rate_limit_rps,
        t.monthly_quota_calls,
        t.is_active
    FROM api_keys ak
    JOIN tenants t ON t.id = ak.tenant_id
    WHERE ak.key_sha256 = p_key_sha256
      AND ak.revoked_at IS NULL
      AND (ak.expires_at IS NULL OR ak.expires_at > NOW())
    LIMIT 1;
$$;

-- Non-superuser application role (NOBYPASSRLS) so FORCE ROW LEVEL SECURITY
-- is actively enforced on every query from api-gateway and arq-worker.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'vihallu_app') THEN
        CREATE ROLE vihallu_app NOLOGIN NOBYPASSRLS NOSUPERUSER NOCREATEDB NOCREATEROLE;
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO vihallu_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON
    tenants, users, api_keys, domain_policies, audit_logs, batch_jobs, usage_meters, feedback_pool
    TO vihallu_app;
GRANT EXECUTE ON FUNCTION app_current_tenant_id(), resolve_active_api_key(CHAR(64)) TO vihallu_app;

COMMIT;
