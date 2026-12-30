# mDNS/DNS-SD

mDNS/DNS-SD is a protocol 
for service discovery in a local area network. It is standardized under RFCs [6762](http://tools.ietf.org/html/rfc6762) and [6763](http://tools.ietf.org/html/rfc6763). mDNS stands for multicast DNS and DNS-SD stands for DNS-Based Service Discovery . The 
protocol is also known by the Bonjour trademark by Apple, or Zeroconf. On Linux, it is implemented in 
the avahi package.

- In mDNS, there is no central DNS server

- mDNS is the technology used to replace the conventional DNS server in a small area network

- If you wish to query an IP whose hostname you are aware of, then you send a multicast message to all the devices in the network asking if any of them identify with the hostname. One of the devices will match the hostname that you are querying. It will then respond with its IP address (again via multicast, to all devices on the network). All the devices on the network can then update their local phonebook (mDNS cache), mapping the hostname with the local IP.

## Implementation

1. avahi – Linux implementation (http://www.avahi.org/)
2. jmDNS – Java implementation (http://jmdns.sourceforge.net/)
3. Android NSD (network service discovery) – Android implementation (https://developer.android.com/develop/connectivity/wifi/use-nsd)
4. Bonjour – MAC OS (installed by default)
5. Bonjour – Windows (https://support.apple.com/kb/DL999?locale=en_US)

## Multicast

In computer networks, multicast communication is the way to send datagrams to
a group of specified receivers with a single transmission. Normally, the computer listens to a multicast IP address and the corresponding port. Once the datagram
is received from the network, the hardware is able to filter the non-interested
MAC addresses and keep the required one


## DNS

- The domain name space consists of a tree of domain names.
- Each node or leaf represents a domain in the domain name space
- Each node or leaf represents a domain in the domain name space.
For each domain, there is one or more Resource Records (RRs) associated with
it. The RR holds the information for the corresponding domain, such as host
address (A or AAAA) records, name server (NS) records and mail exchanger
(MX) records.
- Resource Records (RRs)
  -  NAME: It is an owner name, e.g., the name of the node to which this RR
pertains, it could be “example.local.”
  - TYPE: It indicates the type of the RR, e.g., AAAA means IPv6 address
of a host.
    - A: IPv4 address record record a 32-bit IPv4 address
    - AAAA: IPv6 address record record a 128-bit IPv6 address
    - MX: mail exchange record maps a domain name to a list of message transfer agents for that domain
    - NS: name server record specifies a host which should be
    authoritative for the specified class and domain
    - PTR: pointer record pointer to a canonical name
    - SRV: service locator record used for locate specific service in specific domain
    - TXT: text record for arbitrary human-readable and also
machine-readable text in a DNS record
  - CLASS: It indicates the class of the RR, e.g., IN means the RR is belong
to the Internet. 
  - TTL: It indicates the life cycle of the RR for a specific owner. After the
certain time interval, the information should be consulted again from the
source.
  - RDLENGTH: It specifies the length of the RDATA field.
  - RDATA: It describes the RR, e.g., the RDATA for AAAA type is a specific
128-bit IP address.
- The DNS component installed in the client side is called a DNS resolver. It
is responsible for generating and sequencing the queries that finally achieve a
resolution of the resource sought, e.g., translating a domain name into an IP
address.
- DNS Query and Response
  -  A normal DNS message consists of several sections. There
are 5 sections: Header, Question, Answer, Authority and Additional Sections
    - Header: The header section is always present in a DNS message. The
    header includes fields that specify which of the remaining sections are present,
    and also specify whether the message is a query or a response, a standard query
    or some other opcode, etc
    - Question: The question section is used to carry the "question" in most
    queries, i.e., the parameter that defines what is being asked. The structure consists of QNAME, QTYPE and QCLASS. For example, if QNAME = “www.tue.nl”, QTYPE = “AAAA”, QCLASS = “IN”, it means the IPv6 address of the domain name “www.tue.nl” is asked in the Internet.
    - Answer, Authority and Additional Sections: Answer, authority, and additional sections share the same format, and all of them
    are called resource record (RR) sections. The answer section contains RRs that answer the question; the authority section contains RRs that point toward an
    authoritative name server; the additional records section contains RRs which
    relate to the query, but are not direct answers for the question
    - DNS Queries: The normal DNS query consists of the header and the question
    sections.
    - DNS Responses: All the five sections of Figure 3.5 can be present in the DNS
    response which is generated by the DNS server


## mDNS
- the mDNS protocol is also based on UDP communication.
- Multicast DNS provides the ability to perform DNS-like
operations on the local link in the absence of any conventional unicast
DNS server. Multicast DNS and its companion technology DNS-based
Service Discovery DNS-SD were created to provide the IP networking
with the ease-of-use and autoconfiguration of the system
- Multicast DNS using the
same programming interface, packet formats and operating semantics as
normal DNS does
- Multicast DNS is applied only on the link-local scope, which means
every node in the local area that can be reached without routing. Specifically,
the mDNS data packet will not be forwarded by any router
- In the link-local scope, IETF defines one top-level domain “.local.” which is
reserved for the link-local name used in Multicast DNS.
- When Multicast DNS is implemented, every node is
able to act as both the server and the client. This is the most essential characteristic for mDNS protocol. In principle, when the total number of nodes in the
network is small, Multicast DNS could be extremely efficient.
- Resource Records (RRs)
  - Compared with the traditional RRs, mDNS RRs have the same format and
content.
  - There are two kinds of RR sets for the mDNS protocol: shared and unique
  - Since every node in the local network is able to respond to the certain query and
    the network traffic is preferred to be reduced, the unique resource record set is
    more frequently used by mDNS implementations. Before an mDNS Responder
    claims the ownership of a resource record set, it has to probe to verify that there
    is no other Responder already claims ownership of that RR set. Multicast DNS
    achieves this functionality by performing Probing and Announcing when it is
    starting up. Whenever an mDNS Responder starts up, wakes up from sleep,
    or receives an indication of a network interface “Link Change” event, it has to
    perform the two startup steps: Probing and Announcing
  - In the Probing step, the node multicasts the queries for three consecutive
times using the desired resource record name and class. If there is any conflict
message received from other Responders in the local network, the Responder
has to change the name and repeat the startup step from the beginning
  - In the Announcing step, the Responder must send an unsolicited mDNS response containing all the newly registered resource records in
the answer section to the link-local scope. This unsolicited mDNS response is
used to claim the ownship of the specific resource records. The unsolicited response must be sent at least twice, and the delay between additional unsolicited
responses should be increased by a factor of two for each response.
  - mDNS Query: one-shot mDNS queries and continuous
    ongoing mDNS queries
  - mDNS Response: Compared with the normal DNS response, a small difference is that the Question Section of the mDNS response must be empty.
 

## Reference

https://johanl.win.tue.nl/educ/IoT-Course/mDNS-SD%20Tutorial.pdf

https://pure.tue.nl/ws/portalfiles/portal/47034661/729776-1.pdf


[A beginner&#8217;s guide to mDNS and DNS-SD &#8211; iotespresso.com](https://iotespresso.com/a-beginners-guide-to-mdns-and-dns-sd/)

https://developer.android.com/develop/connectivity/wifi/use-nsd#kotlin

[GitHub - avahi/avahi: Avahi - Service Discovery for Linux using mDNS/DNS-SD -- compatible with Bonjour](https://github.com/avahi/avahi)
