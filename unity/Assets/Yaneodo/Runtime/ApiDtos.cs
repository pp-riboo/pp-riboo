using System;

namespace Yaneodo
{
    [Serializable] public sealed class GuideList { public GuideSummary[] items; }
    [Serializable] public sealed class GuideSummary
    { public string id, title, category, product_number, content_status; public int step_count; }
    [Serializable] public sealed class Guide
    { public string id, title, category, product_number, content_status; public GuideStep[] steps; }
    [Serializable] public sealed class GuideStep
    { public string id, title, instruction, normal_image_url, video_url, model_key, animation_key; public int index; }
    [Serializable] public sealed class CreateSession
    { public string guide_id, mode, analysis_mode; public string progression="verified"; }
    [Serializable] public sealed class Session
    { public string id, guide_id, mode, analysis_mode, progression, current_step_id, content_version; public string[] verified_step_ids, fixture_verified_step_ids, model_trial_verified_step_ids; public bool completed, fixture_completed, model_trial_completed; }
    [Serializable] public sealed class StepRequest { public string step_id; }
    [Serializable] public sealed class AdvanceRequest { public string inspection_id; }
    [Serializable] public sealed class Candidate { public string step_id; public float confidence; }
    [Serializable] public sealed class Bounds2D { public float x, y, width, height; }
    [Serializable] public sealed class Issue
    {
        public string code, message, normal_image_url, correction_text, model_key, animation_key;
        public Bounds2D bbox; public string[] part_ids;
    }
    [Serializable] public sealed class Inspection
    {
        public string id, session_id, parent_inspection_id, source, status, reason, step_id, model_version, data_version;
        public Candidate[] step_candidates; public Issue[] issues; public bool can_advance, can_trial_advance;
    }
    [Serializable] public sealed class ResearchCatalog { public bool enabled; public ResearchModel[] items; }
    [Serializable] public sealed class ResearchModel
    { public string id, title, domain, model_version, data_version, license, evaluation_scope, context_label; public string[] limitations, expected_state_ids; public bool can_advance; }
    [Serializable] public sealed class ResearchScore { public string label; public float score; }
    [Serializable] public sealed class ResearchResult
    {
        public string preview_model_key; public bool correction_ready;
        public string source, model_id, model_version, data_version, domain, expected_state_id, predicted_label, decision, reason, evaluation_scope, coordinate_system;
        public ResearchScore[] scores; public Bounds2D[] regions; public string[] limitations; public bool can_advance;
    }
}
