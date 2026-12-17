"""HTTPS test only. No image, worker request or credential output."""
import http.client,json
def session(refresh=None):
    c=http.client.HTTPSConnection('13.125.241.136',timeout=12)
    h={'X-Riboo-Client':'android-98'}
    if refresh:h['Authorization']='Bearer '+refresh
    c.request('POST','/v1/inspections/session',body=b'',headers=h)
    r=c.getresponse()
    if r.status!=200:raise SystemExit('Session HTTP '+str(r.status))
    data=json.loads(r.read(16384))
    c.close()
    if not data['access'].startswith('a98_') or data['ttl']<1800:raise SystemExit('Invalid access response')
    return data
if __name__=='__main__':
    def get(path,expected):
        c=http.client.HTTPSConnection('13.125.241.136',timeout=12)
        c.request('GET',path)
        resp=c.getresponse()
        if resp.status!=expected:raise SystemExit(path+' HTTP '+str(resp.status))
        body=resp.read(2097152)
        c.close()
        return body
    health=json.loads(get('/healthz',200))
    if health.get('mode')!='guides-and-inspection-queue':raise SystemExit('Queue unavailable')
    books=json.loads(get('/v1/guide-library.json',200))['books']
    if not any(b['product']=='31146' and len(b['steps'])==96 for b in books):raise SystemExit('Guide mismatch')
    get('/v1/inspections/'+'0'*32,401)
    first=session()
    if not first['refresh'].startswith('r98_'):raise SystemExit('Invalid refresh response')
    if first['access']==session(first['refresh'])['access']:raise SystemExit('Access was not rotated')
    c=http.client.HTTPSConnection('13.125.241.136',timeout=12)
    c.request('GET','/v1/inspections/'+'0'*32,headers={'Authorization':'Bearer '+first['access']})
    res=c.getresponse()
    if res.status!=404 or json.loads(res.read(4096)).get('detail')!='Unknown job':
        raise SystemExit('Authenticated job lookup failed')
    c.close()
    print('PASS: HTTPS anonymous registration and renewal')

