-- Token optimization telemetry and shared conversation memory per turn.
ALTER TABLE public.agent_turn_outputs
    ADD COLUMN IF NOT EXISTS token_usage JSONB NULL,
    ADD COLUMN IF NOT EXISTS shared_memory JSONB NULL;
