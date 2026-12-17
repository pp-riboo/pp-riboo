using System;
using System.Text.RegularExpressions;

namespace Yaneodo
{
    [Serializable] public sealed class QueueReply96
    {
        public string id, product, step_id, status, verdict;
        public long expires;
        public bool automatic_advance, validated;
    }
    [Serializable] public sealed class QueueHealth96 { public string status, mode; }
    public static class CloudProtocol96
    {
        public static bool Stage(string stage) => stage!=null &&
            Regex.IsMatch(stage,@"\A(truck-(0[1-9]|[1-5][0-9]|6[0-3])|helicopter-(0[1-9]|[12][0-9]|3[0-3]))\z");
        public static string Origin(string raw) {
            var s=(raw??"").Trim();
            Uri u;
            if(!Uri.TryCreate(s,UriKind.Absolute,out u)||u.Scheme!="https"||u.IsLoopback||
                u.HostNameType!=UriHostNameType.Dns&&u.HostNameType!=UriHostNameType.IPv4||
                u.Host=="192.0.2.10"||u.Host.EndsWith(".example.org",StringComparison.OrdinalIgnoreCase)||
                u.Host.IndexOf('.')<1||u.Port<1||s.IndexOfAny(new[]{'\\','@','#','?','%','\n','\r'})>=0||
                !String.IsNullOrEmpty(u.UserInfo)||u.AbsolutePath!="/")return "";
            return u.GetLeftPart(UriPartial.Authority);
        }
        public static bool Key(string key) => key!=null && Regex.IsMatch(key,@"\A[A-Za-z0-9_~.+/=-]{16,512}\z");
        public static bool Created(QueueReply96 job) => job!=null && job.id!=null &&
            Regex.IsMatch(job.id,@"\A[a-f0-9]{32}\z") && job.status=="queued" && job.expires>0;
        public static string State(QueueReply96 r,string id,string stage) {
            if(r==null||r.id!=id||r.step_id!=stage||r.product!="31146"||!Stage(stage)||r.automatic_advance||r.validated)
                return "invalid";
            switch(r.status) {
                case "queued":case "running":return String.IsNullOrEmpty(r.verdict)?r.status:"invalid";
                case "expired":case "unavailable":return r.status;
                case "done":
                    if(r.verdict=="normal"||r.verdict=="error"||r.verdict=="retake")return r.verdict;
                    break;
            }
            return "invalid";
        }
    }
}
