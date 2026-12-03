using UnityEngine;

namespace Yaneodo
{
    /// <summary>Authored two-panel technical specimen. Not a chosen production origami work.</summary>
    public sealed class FoldModel : MonoBehaviour
    {
        Transform hinge;
        Material faceMaterial, movingMaterial;
        float angle;
        float replayStart;
        string motionKey = "fold";
        public bool Playing { get; set; } = true;
        public bool ShowIncorrect { get; set; }
        public float Angle => angle;

        void Awake()
        {
            faceMaterial = NewMaterial(new Color(0.15f, 0.75f, 0.71f));
            movingMaterial = NewMaterial(new Color(1f, 0.73f, 0.18f));
            CreatePanel("Stationary half", transform, -0.1f, 0, faceMaterial);
            hinge = new GameObject("Fold axis Z - authored hinge").transform;
            hinge.SetParent(transform, false);
            CreatePanel("Moving half", hinge, 0, 0.1f, movingMaterial);
            var axis = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            axis.name = "Fold line"; axis.transform.SetParent(transform, false);
            axis.transform.localRotation = Quaternion.Euler(90, 0, 0);
            axis.transform.localScale = new Vector3(0.0015f, 0.1f, 0.0015f);
            axis.GetComponent<Renderer>().sharedMaterial = NewMaterial(new Color(0.04f, 0.08f, 0.15f));
            Destroy(axis.GetComponent<Collider>());
        }
        static Material NewMaterial(Color color)
        {
            var shader = Resources.Load<Shader>("YaneodoUnlit");
            if (shader == null) shader = Shader.Find("Unlit/Color");
            return new Material(shader) { color = color };
        }
        static void CreatePanel(string name, Transform parent, float left, float right, Material material)
        {
            var go = new GameObject(name, typeof(MeshFilter), typeof(MeshRenderer));
            go.transform.SetParent(parent, false);
            var mesh = new Mesh { name = name + " mesh" };
            mesh.vertices = new[] { new Vector3(left, 0, -.1f), new Vector3(right, 0, -.1f), new Vector3(left, 0, .1f), new Vector3(right, 0, .1f) };
            mesh.triangles = new[] { 0, 2, 1, 1, 2, 3, 1, 2, 0, 3, 2, 1 };
            mesh.RecalculateNormals(); mesh.RecalculateBounds();
            go.GetComponent<MeshFilter>().sharedMesh = mesh;
            go.GetComponent<MeshRenderer>().sharedMaterial = material;
        }
        void Update()
        {
            if (Playing)
            {
                float progress = Mathf.PingPong((Time.unscaledTime - replayStart) * .22f, 1);
                angle = Mathf.SmoothStep(0, 178, motionKey == "unfold" ? 1 - progress : progress);
            }
            if (hinge != null) hinge.localRotation = Quaternion.Euler(0, 0, ShowIncorrect ? -angle : angle);
            if (movingMaterial != null) movingMaterial.color = ShowIncorrect ? new Color(.96f, .26f, .29f) : new Color(1, .73f, .18f);
        }
        public void SetAngle(float value) { Playing = false; angle = Mathf.Clamp(value, 0, 178); }
        public void Replay() { Playing = true; ShowIncorrect = false; replayStart = Time.unscaledTime; }
        public bool SetMotion(string key)
        {
            if (key != "fold" && key != "unfold" && key != "fold-half") { Playing = false; return false; }
            motionKey = key == "unfold" ? "unfold" : "fold"; Replay(); return true;
        }
        void OnDestroy()
        {
            foreach (var filter in GetComponentsInChildren<MeshFilter>()) if (filter.sharedMesh != null && filter.sharedMesh.name.EndsWith(" mesh")) Destroy(filter.sharedMesh);
            foreach (var renderer in GetComponentsInChildren<Renderer>()) if (renderer.sharedMaterial != null) Destroy(renderer.sharedMaterial);
        }
    }
}
