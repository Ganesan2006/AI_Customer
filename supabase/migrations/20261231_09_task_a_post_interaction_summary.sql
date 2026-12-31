-- Milestone 4 Task A: Post-Interaction Summary fields
ALTER TABLE public.coaching_reports
    ADD COLUMN IF NOT EXISTS quality_breakdown JSONB NOT NULL DEFAULT '{}'::jsonb,
    ADD COLUMN IF NOT EXISTS per_turn_sentiment JSONB NOT NULL DEFAULT '[]'::jsonb,
    ADD COLUMN IF NOT EXISTS escalation_moments JSONB NOT NULL DEFAULT '[]'::jsonb;
