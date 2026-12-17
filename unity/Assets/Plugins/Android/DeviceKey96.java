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
    private static final String ALIAS="riboo.device.v1";
    private static java.io.File location(Activity a) {
        return new java.io.File(a.getNoBackupFilesDir(),"inspection96.dat");
    }
    public static synchronized void clear(Activity a){
        pending=null;
        latest++;
        location(a).delete();
        try {
            java.security.KeyStore s=java.security.KeyStore.getInstance("AndroidKeyStore");
            s.load(null); s.deleteEntry(ALIAS);
        }catch(Exception ignored){}
    }
    public static synchronized boolean remember(Activity a,String origin,String key) {
        try{
            clear(a);
            javax.crypto.KeyGenerator gen=javax.crypto.KeyGenerator.getInstance("AES","AndroidKeyStore");
            gen.init(new android.security.keystore.KeyGenParameterSpec.Builder(ALIAS,3)
                .setBlockModes("GCM").setEncryptionPaddings("NoPadding").build());
            javax.crypto.Cipher c=javax.crypto.Cipher.getInstance("AES/GCM/NoPadding");
            c.init(javax.crypto.Cipher.ENCRYPT_MODE,gen.generateKey());
            c.updateAAD(origin.getBytes("UTF-8"));
            byte[] encrypted=c.doFinal(key.getBytes("UTF-8"));
            if(c.getIV().length!=12)return false;
            try(java.io.FileOutputStream out=new java.io.FileOutputStream(location(a))){
                out.write(c.getIV());out.write(encrypted);
            }
            return true;
        }catch(Exception e){clear(a);return false;}
    }
    public static synchronized String restore(Activity a,String origin) {
        if(!location(a).isFile())return null;
        try {
            byte[] raw=java.nio.file.Files.readAllBytes(location(a).toPath());
            java.security.KeyStore s=java.security.KeyStore.getInstance("AndroidKeyStore");
            s.load(null);
            javax.crypto.Cipher c=javax.crypto.Cipher.getInstance("AES/GCM/NoPadding");
            c.init(javax.crypto.Cipher.DECRYPT_MODE,s.getKey(ALIAS,null),new javax.crypto.spec.GCMParameterSpec(128,raw,0,12));
            c.updateAAD(origin.getBytes("UTF-8"));
            return new String(c.doFinal(raw,12,raw.length-12),"UTF-8");
        }catch(Exception e){clear(a);return null;}
    }
    private static String readKey(InputStream stream) throws Exception {
        java.io.BufferedInputStream in=new java.io.BufferedInputStream(stream);
        in.mark(4);
        boolean zip=in.read()==80 && in.read()==75;
        in.reset();
        InputStream src=in;
        if(zip){
            java.util.zip.ZipInputStream z=new java.util.zip.ZipInputStream(in);
            java.util.zip.ZipEntry entry=z.getNextEntry();
            if(entry==null || !"riboo-v5-device".equals(entry.getName()))return null;
            src=z;
        }
        byte[] buf=new byte[520];
        try{
            int size=0,n;
            while(size<buf.length&&(n=src.read(buf,size,buf.length-size))>0)size+=n;
            if(size>=buf.length)return null;
            String text=new String(buf,0,size,"UTF-8").replaceFirst("^\\uFEFF","").trim();
            return text.matches("[A-Za-z0-9_~.+/=-]{16,512}")?text:null;
        }finally{Arrays.fill(buf,(byte)0);src.close();}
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
            String key=null;
            try(InputStream stream=a.getContentResolver().openInputStream(data.getData())){
                key=readKey(stream);
            }catch(Exception ignored){}
            final String picked=key;
            a.runOnUiThread(()->finishKey(picked));
        }).start();
    }
}
