using System;
using System.Reflection;
using UnityEngine;
namespace Yaneodo.Editor {
 public static class TruckReview60Smoke {
  public static void Run() {
   var hint=JsonUtility.FromJson<Assist39>("{\"source\":\"model\",\"model_key\":\"truck31146-real-review\",\"category\":\"uncertain\",\"error_score\":0.82,\"can_advance\":false,\"real_photo_validated\":false}");
   // Unity may materialize an empty nested class for a missing JSON field.
   if(hint.can_advance||!string.IsNullOrEmpty(hint.correction?.expected_part_id)||Mathf.Abs(hint.error_score-.82f)>.001f)throw new Exception("Unsafe review DTO");
   var check=typeof(GuideExperience).GetMethod("HasTruckCorrection",BindingFlags.Static|BindingFlags.NonPublic);
   if((bool)check.Invoke(null,new object[]{new ArrivalStep{model_key="truck31146-step-02"},hint}))throw new Exception("Review invented a repair");
   ResourceComparison42.Run();
   Truck31146Render.Render();
   Debug.Log("TRUCK_REVIEW60_3D_AR_CONTRACT_OK physical_device_verified=false");
  }
 }
}
