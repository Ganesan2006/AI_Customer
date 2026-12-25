-- ==============================================================================
-- 08. RLS Policies & Permissions Fixes for Coaching Reports, Sessions, Messages,
--     and Agent Turn Outputs
-- ==============================================================================

-- 1. Enable manager overrides (UPDATE) on coaching_reports
DROP POLICY IF EXISTS "Allow update access to coaching_reports" ON public.coaching_reports;
CREATE POLICY "Allow update access to coaching_reports"
    ON public.coaching_reports FOR UPDATE
    TO anon, authenticated
    USING (true)
    WITH CHECK (true);

-- 2. Enable rollback / cleanup deletes on sessions and messages for backend roles
DROP POLICY IF EXISTS "Allow delete access to sessions" ON public.sessions;
CREATE POLICY "Allow delete access to sessions"
    ON public.sessions FOR DELETE
    TO anon, authenticated
    USING (true);

DROP POLICY IF EXISTS "Allow delete access to messages" ON public.messages;
CREATE POLICY "Allow delete access to messages"
    ON public.messages FOR DELETE
    TO anon, authenticated
    USING (true);

-- 3. Ensure agent_turn_outputs (created after migration 04) has RLS and grants
ALTER TABLE IF EXISTS public.agent_turn_outputs ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS "Allow service role full access to agent_turn_outputs" ON public.agent_turn_outputs;
CREATE POLICY "Allow service role full access to agent_turn_outputs"
    ON public.agent_turn_outputs FOR ALL
    TO service_role
    USING (true)
    WITH CHECK (true);

DROP POLICY IF EXISTS "Allow anon/authenticated access to agent_turn_outputs" ON public.agent_turn_outputs;
CREATE POLICY "Allow anon/authenticated access to agent_turn_outputs"
    ON public.agent_turn_outputs FOR ALL
    TO anon, authenticated
    USING (true)
    WITH CHECK (true);

GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.agent_turn_outputs TO anon, authenticated, service_role;
