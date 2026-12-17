using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

namespace Yaneodo
{
    public sealed partial class GuideExperience
    {
        [Serializable] sealed class LooseCatalog { public string[] designs; }
        [Serializable] sealed class LooseResult
        {
            public string source, scope, product_number, model_version, status;
            public string[] candidate_ids, next_ids, alternative_ids;
            public bool can_advance, auto_show;
        }
        LooseResult loosePartResult;
        LooseCatalog looseCatalog;
        Texture2D looseAtlas;
        bool loosePrimary, looseExtra;

        void StartLoosePart()
        {
            loosePartResult = null;
            OpenPhoto39("loose-part", null, Page.Arrival);
        }

        IEnumerator SubmitLoosePart(int revision)
        {
            LooseResult result = null;
            if (looseCatalog==null)
            {
                var asset=Resources.Load<TextAsset>("Loose31146/catalog");
                if(asset!=null) looseCatalog=JsonUtility.FromJson<LooseCatalog>(asset.text);
                looseAtlas=Resources.Load<Texture2D>("Loose31146/parts");
            }
            byte[] jpeg=selected39.EncodeToJPG(94);
            bool local=DevicePartsAvailable();
            bool preferServer=PlayerPrefs.HasKey("yaneodo.api_url");
            if (!local || preferServer)
                yield return api.Photo39<LooseResult>("/v1/guide-parts/loose",jpeg,null,
                    data=>result=data,ignored=>{}, galleryPhoto39?"gallery":"camera","31146");
            if (revision!=photoRevision39 || page!=Page.FindPhoto || photoPurpose39!="loose-part") yield break;
            bool fromDevice=local && result==null;
            if (fromDevice) yield return ReadDevicePart(jpeg,looseCatalog?.designs,data=>result=data);
            if (revision!=photoRevision39 || page!=Page.FindPhoto || photoPurpose39!="loose-part") yield break;
            if (result==null)
            {
                notice=fromDevice?"기기에서 부품을 분석하지 못했어요. 다시 시도해 주세요.":"부품 검색 서버에 연결할 수 없어요. 설정에서 서버 주소를 확인해 주세요.";
                yield break;
            }
            var ids=new HashSet<string>();
            bool known(string id) => !string.IsNullOrEmpty(id) && Array.IndexOf(looseCatalog.designs,id)>=0 && ids.Add(id);
            bool valid=looseCatalog?.designs!=null && result.scope=="isolated_part" && result.source=="model"
                && result.product_number=="31146" && result.model_version==(fromDevice?"31146-loose-device-1":"31146-loose-parts-1") && !result.can_advance
                && result.candidate_ids!=null && result.next_ids!=null && result.alternative_ids!=null && result.alternative_ids.Length<=3
                && ((result.status=="candidates" && result.candidate_ids.Length==3 && result.next_ids.Length==3) ||
                    (result.status=="uncertain" && result.candidate_ids.Length==0 && result.next_ids.Length==0 && result.alternative_ids.Length==0 && !result.auto_show))
                && Array.TrueForAll(result.candidate_ids,known) && Array.TrueForAll(result.next_ids,known) && Array.TrueForAll(result.alternative_ids,known);
            if (!valid) { notice="부품 후보를 읽지 못했어요. 다시 시도해 주세요."; yield break; }
            loosePartResult=result;
            loosePrimary=result.auto_show;
            looseExtra=false;
            truckPartsBack=Page.Arrival;
            truckPartScroll=Vector2.zero;
            Go(Page.TruckParts);
            Debug.Log("LOOSE31146_RESULT "+result.status);
        }

        void LooseRow(string[] designs,float y)
        {
            for(int i=0;i<designs.Length;i++)
            {
                var id=designs[i];
                int idx=Array.IndexOf(looseCatalog.designs,id);
                var cell=new Rect(3+i*110,y,101,91);
                Card(cell,Color.white);
                if(looseAtlas!=null)
                    GUI.DrawTextureWithTexCoords(new Rect(cell.x+19,y+3,62,62),looseAtlas,
                        new Rect((idx%10)*.1f,1f-(idx/10+1)*.1f,.1f,.1f));
                Label(cell.x,y+64,101,23,id+" ↗",14,teal,true,TextAnchor.MiddleCenter);
                if(Time.unscaledTime>stepsDragUntil && GUI.Button(cell,GUIContent.none,GUIStyle.none))
                    Application.OpenURL("https://rebrickable.com/parts/"+Uri.EscapeDataString(id)+"/");
            }
        }

        void LoosePartPage()
        {
            Header("낱개 부품 찾기",Page.Arrival,false);
            bool found=loosePartResult.status=="candidates";
            Label(20,82,350,42,found?"부품 모양을 비교해 보세요":"부품 윤곽을 찾기 어려워요",23,ink,true);
            Picture(new Rect(20,135,110,92),selected39);
            Label(144,133,220,97,found?"돌기 수, 길이, 옆면을 살펴보세요. 부품 번호를 누르면 상세 사진이 열려요.":
                "단색 바닥에 부품 하나를 놓고 가까이서 찍어 주세요.",15,muted);
            if(found)
            {
                var area=new Rect(20,239,350,Mathf.Max(90,height-345));
                float total=!loosePrimary?55:!looseExtra?184:loosePartResult.alternative_ids.Length>0?435:285;
                truckPartScroll=GUI.BeginScrollView(area,truckPartScroll,new Rect(0,0,331,total));
                if(!loosePrimary)
                {
                    if(Btn(new Rect(3,0,321,44),"비슷한 부품 후보 3개 보기",pale,teal)) loosePrimary=true;
                }
                else
                {
                    Label(3,0,318,28,"사진과 비교할 후보",15,ink,true);
                    LooseRow(loosePartResult.candidate_ids,31);
                    if(Btn(new Rect(3,135,321,39),looseExtra?"추가 후보 접기":"다른 후보 더 보기",pale,teal))
                        looseExtra=!looseExtra;
                    if(looseExtra)
                    {
                        LooseRow(loosePartResult.next_ids,184);
                        if(loosePartResult.alternative_ids.Length>0)
                        {
                            Label(3,284,318,28,"함께 비교할 부품",14,muted);
                            LooseRow(loosePartResult.alternative_ids,315);
                        }
                    }
                }
                GUI.EndScrollView();
            }
            Primary("다른 부품 찍기",StartLoosePart);
        }
    }
}
