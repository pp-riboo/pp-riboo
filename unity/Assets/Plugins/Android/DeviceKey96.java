package org.ppriboo.yaneodo;

import android.app.Activity;
import android.app.Fragment;
import android.content.Intent;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import com.unity3d.player.UnityPlayer;
import java.io.InputStream;
import java.util.Arrays;

/** Read only one explicitly chosen local document. Never send the secret through Unity messages. */
public final class DeviceKey96 extends Fragment {
    private static int latest;
    private static String pending;
    public static synchronized String take(int id) {
        if (latest!=id) return null;
        String key=pending; pending=null; return key;
    }
    public static synchronized void pick(Activity a, String target) {
        int id=++latest; pending=null;
        a.runOnUiThread(()->{
            try {
                DeviceKey96 f=new DeviceKey96();
                Bundle b=new Bundle();
                b.putInt("id",id); b.putString("target",target);
                f.setArguments(b);
                a.getFragmentManager().beginTransaction().add(f,"RibooKey"+id).commit();
            }catch(Exception e){send(id,target,null);}
        });
    }
    private static synchronized void send(int id,String target,String key){
        if(id!=latest)return;
        pending=key;
        UnityPlayer.UnitySendMessage(target,"KeyReceived96",Integer.toString(id));
        new Handler(Looper.getMainLooper()).postDelayed(()->take(id),30000L);
    }
    @Override public void onCreate(Bundle state){
        super.onCreate(state);
        if(state!=null)return;
        try{
            Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.setType("*/*"); i.putExtra(Intent.EXTRA_LOCAL_ONLY,true);
            startActivityForResult(i,96);
        }catch(Exception e){finishKey(null);}
    }
    private void finishKey(String key){
        Bundle b=getArguments();
        send(b.getInt("id"),b.getString("target"),key);
        if(getFragmentManager()!=null)getFragmentManager().beginTransaction().remove(this).commitAllowingStateLoss();
    }
    @Override public void onActivityResult(int request,int result,Intent data){
        if(request!=96||result!=Activity.RESULT_OK||data==null||data.getData()==null||
           !"content".equals(data.getData().getScheme())){finishKey(null);return;}
        final Activity a=getActivity();
        new Thread(()->{
            byte[] buf=new byte[520];
            String key=null;
            try(InputStream stream=a.getContentResolver().openInputStream(data.getData())){
                int size=0,n;
                while(size<buf.length&&(n=stream.read(buf,size,buf.length-size))>0)size+=n;
                if(size<buf.length){
                    String text=new String(buf,0,size,"UTF-8").replaceFirst("^\\uFEFF","").trim();
                    if(text.matches("[A-Za-z0-9_~.+/=-]{16,512}"))key=text;
                }
            }catch(Exception ignored){}finally{Arrays.fill(buf,(byte)0);}
            final String picked=key;
            a.runOnUiThread(()->finishKey(picked));
        }).start();
    }
}
