/* Partition the column-major Matrix Market stream by original 10x library. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <inttypes.h>
#define CHECK(a) do { if (!(a)) { fprintf(stderr,"Input or I/O error at %d\n",__LINE__); exit(1); } } while(0)
static inline uint32_t field(char **p) {
    char *s=*p;
    uint64_t a=0;
    CHECK(*s>='0'&&*s<='9');
    while (*s>='0'&&*s<='9') {a=10*a+(uint32_t)(*s-'0'); s++;}
    CHECK(a>0 && a<=UINT32_MAX && (*s==' '||*s=='\n'||*s=='\r'));
    *p=s+1;
    return (uint32_t)a;
}
int main(void) {
    char buf[512];
    FILE *b=fopen("ms.lib","rb"), *o[8];
    CHECK(b);
    uint8_t lib[81059];
    CHECK(fread(lib,1,81059,b)==81059 && fgetc(b)==EOF);
    fclose(b);
    for(int i=0;i<8;i++) {
        snprintf(buf,sizeof buf,"ms%d.bin",i+1);
        o[i]=fopen(buf,"wb");CHECK(o[i]);setvbuf(o[i],NULL,_IOFBF,1048576);
    }
    do {CHECK(fgets(buf,sizeof buf,stdin));} while(buf[0]=='%');
    unsigned f,c,n;
    CHECK(sscanf(buf,"%u%u%u",&f,&c,&n)==3&&f==302719&&c==81059&&n==365129575);
    uint32_t cnt=0, prev=0;
    while(fgets(buf,sizeof buf,stdin)) {
        char *p=buf;
        uint32_t row=field(&p),col=field(&p),v=field(&p);
        CHECK(row<=f&&col<=c&&col>=prev);
        prev=col;
        uint32_t xyz[3]={col-1,row-1,v};
        unsigned j=lib[col-1]-1;
        CHECK(j<8&&fwrite(xyz,sizeof xyz,1,o[j])==1);
        cnt++;
    }
    CHECK(!ferror(stdin)&&cnt==n);
    for(int j=0;j<8;j++) CHECK(fclose(o[j])==0);
    fprintf(stderr,"Read %u entries for %u columns.\n",cnt,c);
    return 0;
}
