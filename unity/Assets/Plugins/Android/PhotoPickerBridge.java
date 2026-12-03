package org.ppriboo.yaneodo;

import android.app.Activity;
import android.app.Fragment;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import com.unity3d.player.UnityPlayer;
import java.io.InputStream;
import java.io.ByteArrayOutputStream;
import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileOutputStream;

/** Only a user-selected image URI. No gallery enumeration, metadata copy or storage permission. */
public class PhotoPickerBridge extends Fragment {
    private String target,method;
    public static void pick(final Activity activity,final String target,final String method){
        activity.runOnUiThread(()->{
            PhotoPickerBridge f=new PhotoPickerBridge();Bundle b=new Bundle();b.putString("target",target);b.putString("method",method);f.setArguments(b);
            activity.getFragmentManager().beginTransaction().add(f,"YaneodoPhotoPicker").commit();
        });
    }
    @Override public void onCreate(Bundle b){
        super.onCreate(b);target=getArguments().getString("target");method=getArguments().getString("method");
        if(b==null){Intent i=new Intent(Intent.ACTION_OPEN_DOCUMENT);i.addCategory(Intent.CATEGORY_OPENABLE);i.setType("image/*");startActivityForResult(i,34);}
    }
    @Override public void onActivityResult(int request,int result,Intent data){
        String value="";
        if(request==34 && result==Activity.RESULT_OK && data!=null && data.getData()!=null){
            try(InputStream in=getActivity().getContentResolver().openInputStream(data.getData());ByteArrayOutputStream bytes=new ByteArrayOutputStream()){
                byte[] buf=new byte[8192];int count,total=0;
                while((count=in.read(buf))!=-1){total+=count;if(total>16*1024*1024)throw new IllegalArgumentException("image size");bytes.write(buf,0,count);}
                byte[] encoded=bytes.toByteArray();BitmapFactory.Options size=new BitmapFactory.Options();size.inJustDecodeBounds=true;BitmapFactory.decodeByteArray(encoded,0,encoded.length,size);
                // Accept bounded high-resolution phone originals; decode only the sampled bitmap.
                // The server still receives the resized JPEG under its existing upload limits.
                if(size.outWidth<=0||size.outHeight<=0||Math.max(size.outWidth,size.outHeight)>10000||(long)size.outWidth*size.outHeight>64000000)throw new IllegalArgumentException("image dimensions");
                // Apply orientation to pixels before re-encoding without EXIF/GPS.
                BitmapFactory.Options opts=new BitmapFactory.Options();opts.inSampleSize=1;
                while(Math.max(size.outWidth,size.outHeight)/opts.inSampleSize>1600)opts.inSampleSize*=2;
                Bitmap bitmap=BitmapFactory.decodeByteArray(encoded,0,encoded.length,opts);if(bitmap==null)throw new IllegalArgumentException("image format");
                int orientation=1;try{orientation=new ExifInterface(new ByteArrayInputStream(encoded)).getAttributeInt(ExifInterface.TAG_ORIENTATION,1);}catch(Exception ignored){}
                Matrix transform=new Matrix();
                switch(orientation){case 2:transform.setScale(-1,1);break;case 3:transform.setRotate(180);break;case 4:transform.setScale(1,-1);break;case 5:transform.setRotate(90);transform.postScale(-1,1);break;case 6:transform.setRotate(90);break;case 7:transform.setRotate(270);transform.postScale(-1,1);break;case 8:transform.setRotate(270);break;}
                if(orientation>1&&orientation<=8){Bitmap upright=Bitmap.createBitmap(bitmap,0,0,bitmap.getWidth(),bitmap.getHeight(),transform,true);if(upright!=bitmap)bitmap.recycle();bitmap=upright;}
                File file=new File(getActivity().getCacheDir(),"yaneodo-selected-photo.jpg");
                try(FileOutputStream output=new FileOutputStream(file)){bitmap.compress(Bitmap.CompressFormat.JPEG,95,output);}bitmap.recycle();value=file.getAbsolutePath();
            }catch(Exception error){value="ERROR";}
        }
        UnityPlayer.UnitySendMessage(target,method,value);getFragmentManager().beginTransaction().remove(this).commitAllowingStateLoss();
    }
}
