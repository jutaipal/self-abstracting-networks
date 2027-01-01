/* Stream the original one-based UMI triplets on stdin (uncompressed).
   Sum human UMIs and number of cells detecting a gene, per biological block. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#define NC 799317u
#define NG 110983u
#define NH 58347u
#define NB 756u
static uint32_t group[NC+1],gene[NG+1],seen[NG+1];
static uint32_t sums[NB][NH],detected[NB][NH];
static uint64_t raw[NB],rows;
static void fail(const char *s){fprintf(stderr,"%s after %" PRIu64 " entries\n",s,rows);exit(2);}
static void load(const char *path,uint32_t *a,unsigned n,unsigned hi){
    FILE *f=fopen(path,"r");
    if(!f)fail(path);
    for(unsigned i=1;i<=n;i++)if(fscanf(f,"%u",a+i)!=1||a[i]>hi)fail("bad index");
    int c;
    if(fscanf(f,"%d",&c)!=EOF)fail("extra indices");
    fclose(f);
}
static void save(const char *p,const void *a,size_t bytes){
    FILE *f=fopen(p,"wb");
    if(!f || fwrite(a,1,bytes,f)!=bytes || fclose(f))fail("write failed");
}
int main(void){
    load("groups.txt",group,NC,NB);
    load("genes.txt",gene,NG,NH);
    unsigned token=0,field=0,g=0,c=0,last=0;
    static unsigned char buf[1<<20];
    size_t n;
    while((n=fread(buf,1,sizeof buf,stdin)))for(size_t i=0;i<n;i++){
        unsigned ch=buf[i];
        if(ch>='0'&&ch<='9'){
            if(token>10000000)fail("oversize field");
            token=10*token+ch-'0';
        }else if(ch=='\t' && !field){g=token;token=0;field=1;}
        else if(ch=='\t' && field==1){c=token;token=0;field=2;}
        else if(ch=='\n' && field==2){
            if(!g||g>NG||!c||c>NC||c<last||!token||seen[g]==c)fail("noncanonical entry");
            seen[g]=c;last=c;rows++;
            if(group[c]){
                size_t j=group[c]-1;
                raw[j]+=token;
                if(gene[g]){
                    size_t k=gene[g]-1;
                    if(sums[j][k]>UINT32_MAX-token)fail("overflow");
                    sums[j][k]+=token;detected[j][k]++;
                }
            }
            token=field=0;
        }else fail("bad delimiter");
    }
    if(ferror(stdin)||field||token||last!=NC)fail("truncated input");
    save("counts.u32",sums,sizeof sums);
    save("detect.u32",detected,sizeof detected);
    save("whole.u64",raw,sizeof raw);
    printf("Read %" PRIu64 " nonzero entries. Last cell %u.\n",rows,last);
}
