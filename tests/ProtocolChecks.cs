using System;
using Yaneodo;
class Checks {
 static int count;
 static void Must(bool v){if(!v)throw new Exception("Failure at test "+count);count++;}
 public static void Main(){
  foreach(var k in new[]{"truck","helicopter"})for(int n=1;n<=(k=="truck"?63:33);n++)Must(CloudProtocol96.Stage(k+"-"+n.ToString("D2")));
  foreach(var k in new[]{"truck-00","truck-64","helicopter-34","truck-01?bad","truck-01\n","car-01","",null})Must(!CloudProtocol96.Stage(k));
  Must(CloudProtocol96.Origin("https://storage.example.net/")=="https://storage.example.net");
  foreach(var s in new[]{"http://storage.example.net","https://192.0.2.10","https://localhost","https://127.0.0.1","https://a.io/a","https://a.io?test","https://foo@a.io","https://a.io#hello",""})Must(CloudProtocol96.Origin(s)=="");
  Must(!CloudProtocol96.Key("abc\ndef")&&CloudProtocol96.Key(new string('x',32)));
  var j=new QueueReply96{ id=new string('a',32), status="queued", expires=1000};
  Must(CloudProtocol96.Created(j)); j.id="../bad";Must(!CloudProtocol96.Created(j));j.id=new string('b',32);
  j.product="31146";j.step_id="truck-11";
  foreach(var s in new[]{"queued","running","unavailable","expired"}){j.status=s;Must(CloudProtocol96.State(j,j.id,j.step_id)==s);}
  j.status="done";
  foreach(var v in new[]{"normal","error","retake"}){j.verdict=v;Must(CloudProtocol96.State(j,j.id,j.step_id)==v);}
  j.verdict="other";Must(CloudProtocol96.State(j,j.id,j.step_id)=="invalid");
  j.verdict="normal";Must(CloudProtocol96.State(j,j.id,"truck-12")=="invalid");Must(CloudProtocol96.State(j,"other",j.step_id)=="invalid");
  j.automatic_advance=true;Must(CloudProtocol96.State(j,j.id,j.step_id)=="invalid");
  j.automatic_advance=false;j.validated=true;Must(CloudProtocol96.State(j,j.id,j.step_id)=="invalid");
  j.validated=false;j.product="31040";Must(CloudProtocol96.State(j,j.id,j.step_id)=="invalid");
  Console.WriteLine("Cloud protocol checks passed: "+count);
 }
}
