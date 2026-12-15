package org.ppriboo.yaneodo;

import android.app.Activity;
import android.app.Fragment;
import android.content.ContentResolver;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import com.unity3d.player.UnityPlayer;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.util.Arrays;

/** USB review only. Decode a single local selection. No app cache file, media index scan, or persistent URI grant. */
public final class MemoryPhoto81 extends Fragment {
    private static final Handler main = new Handler(Looper.getMainLooper());
    private static byte[] pending;
    private static int generation;
    private static synchronized void wipe() {
        if(pending!=null)Arrays.fill(pending,(byte)0);
        pending=null;
    }
    public static synchronized byte[] take(int id) {
        if(id!=generation)return null;
        byte[] image=pending;pending=null;return image;
    }
    public static synchronized void invalidate(int id) {
        if(id==generation){generation++;wipe();}
    }
    public static synchronized int pick(Activity activity,String target) {
        final int id=++generation;
        wipe();
        activity.runOnUiThread(()->{
            try{
                MemoryPhoto81 p=new MemoryPhoto81();
                Bundle b=new Bundle();
                b.putInt("request",id);b.putString("target",target);p.setArguments(b);
                activity.getFragmentManager().beginTransaction().add(p,"RibooPick"+id).commit();
            }catch(Exception ex){post(id,target,null,"error");}
        });
        return id;
    }
    private static synchronized void post(int id,String target,byte[] bytes,String result) {
        if(id!=generation)return;
        pending=bytes;
        UnityPlayer.UnitySendMessage(target,"PhotoResult81",id+"/"+result);
        main.postDelayed(()->invalidate(id),30000L);
    }
    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if(saved!=null)return;
        try{
            Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);
            i.addCategory(Intent.CATEGORY_OPENABLE);
            i.putExtra(Intent.EXTRA_LOCAL_ONLY,true);i.setType("image/*");
            startActivityForResult(i,81);
        }catch(Exception e){
            post(getArguments().getInt("request"),getArguments().getString("target"),null,"error");
            getFragmentManager().beginTransaction().remove(this).commitAllowingStateLoss();
        }
    }
    @Override public void onActivityResult(int request,int result,Intent data) {
        int id=getArguments().getInt("request");String target=getArguments().getString("target");
        Uri src=(data==null?null:data.getData());
        if(request!=81||result!=Activity.RESULT_OK||src==null){
            post(id,target,null,"cancel");
        }else if(!"content".equals(src.getScheme())){
            post(id,target,null,"error");
        }else{
            ContentResolver cr=getActivity().getApplicationContext().getContentResolver();
            new Thread(()->{
                try{
                    byte[] data81=read(cr,src);
                    main.post(()->post(id,target,data81,"ready"));
                }catch(Exception|OutOfMemoryError e){
                    main.post(()->post(id,target,null,"error"));
                }
            },"Photo81").start();
        }
        getFragmentManager().beginTransaction().remove(this).commitAllowingStateLoss();
    }
    private static byte[] read(ContentResolver cr,Uri src) throws Exception {
        byte[] raw;
        try(InputStream in=cr.openInputStream(src);ByteArrayOutputStream out=new ByteArrayOutputStream()){
            byte[] block=new byte[16384];int n;
            while((n=in.read(block))!=-1){
                if(out.size()+n>16*1024*1024)throw new IllegalArgumentException();
                out.write(block,0,n);
            }
            raw=out.toByteArray();
        }
        BitmapFactory.Options size=new BitmapFactory.Options();size.inJustDecodeBounds=true;
        BitmapFactory.decodeByteArray(raw,0,raw.length,size);
        int w=size.outWidth,h=size.outHeight;
        if(Math.min(w,h)<64||Math.max(w,h)>10000||(long)w*h>64000000L)throw new IllegalArgumentException();
        int orientation=1;
        try{
            orientation=new ExifInterface(new ByteArrayInputStream(raw)).getAttributeInt(ExifInterface.TAG_ORIENTATION,1);
        }catch(Exception e){/* Some image formats have no EXIF parser. */}
        BitmapFactory.Options options=new BitmapFactory.Options();
        options.inSampleSize=1;
        while(Math.max(w,h)/options.inSampleSize>2160)options.inSampleSize*=2;
        Bitmap image=BitmapFactory.decodeByteArray(raw,0,raw.length,options);
        Arrays.fill(raw,(byte)0);
        if(image==null)throw new IllegalArgumentException();
        try{
            Matrix m=new Matrix();
            switch(orientation) {
                case 2:m.setScale(-1,1);break;
                case 3:m.setRotate(180);break;
                case 4:m.setScale(1,-1);break;
                case 5:m.setRotate(90);m.postScale(-1,1);break;
                case 6:m.setRotate(90);break;
                case 7:m.setRotate(-90);m.postScale(-1,1);break;
                case 8:m.setRotate(-90);break;
            }
            float s=Math.min(1f,1080f/Math.max(image.getWidth(),image.getHeight()));
            m.postScale(s,s);
            Bitmap fixed=Bitmap.createBitmap(image,0,0,image.getWidth(),image.getHeight(),m,true);
            if(fixed!=image){image.recycle();image=fixed;}
            // Only newly encoded pixels may cross the in-process bridge.
            try(ByteArrayOutputStream out=new ByteArrayOutputStream()){
                if(!image.compress(Bitmap.CompressFormat.PNG,100,out)||out.size()>6000000)throw new IllegalArgumentException();
                return out.toByteArray();
            }
        }finally{image.recycle();}
    }
}
