-- Stage 2 parallel execution outputs and employee reply evaluations per customer turn.
ALTER TABLE public.agent_turn_outputs
    ADD COLUMN IF NOT EXISTS coaching_suggestion JSONB NULL,
    ADD COLUMN IF NOT EXISTS escalation_risk JSONB NULL,
    ADD COLUMN IF NOT EXISTS reply_evaluation JSONB NULL,
    ADD COLUMN IF NOT EXISTS agent_statuses JSONB NULL;

-- Allow updates to attach reply_evaluation after the support agent sends a reply.
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1
        FROM pg_policies
        WHERE schemaname = 'public'
          AND tablename = 'agent_turn_outputs'
          AND policyname = 'Allow update access to agent_turn_outputs'
    ) THEN
        CREATE POLICY "Allow update access to agent_turn_outputs"
            ON public.agent_turn_outputs FOR UPDATE
            TO anon, authenticated
            USING (true)
            WITH CHECK (true);
    END IF;
END $$;
